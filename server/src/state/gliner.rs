use std::path::Path;
use std::sync::Arc;

use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, PackageManifest};
use turbo_analysis_embed::{EncoderOptions, Precision};
use turbo_gliner::package::Manifest;
use turbo_relation::Gliner2Relations;

use super::{LoadError, Served, State};
use crate::api::{
    Failure, TURBO_E_BUNDLE_INVALID, TURBO_E_BUNDLE_NO_ARTIFACT, TURBO_E_UNSUPPORTED, TURBO_E_UNSUPPORTED_OPTION,
};
use crate::capabilities::Placement;
use crate::config::Device;

#[derive(Clone, Copy)]
enum PackageKind {
    Gliner,
    Gliner2,
}

enum LoadedPackage {
    Gliner(Arc<turbo_gliner::Model>, Option<u32>),
    Gliner2(Arc<Gliner2Relations>, Option<u32>),
}

struct Target<'a> {
    path: &'a Path,
    kind: PackageKind,
    call: &'static str,
    has_core: bool,
    precision: Precision,
}

fn failure(served: &Served, call: &'static str, code: i32, field: u32, message: String) -> LoadError {
    LoadError { model: served.name.clone(), call, failure: Failure::new(code, field, message), fields: &[] }
}

fn check_precision(served: &Served, call: &'static str) -> Result<Precision, LoadError> {
    match served.config.precision {
        turbo::TURBO_PRECISION_MODEL => Ok(Precision::Model),
        turbo::TURBO_PRECISION_EXACT => Ok(Precision::Exact),
        other => Err(failure(
            served,
            call,
            TURBO_E_UNSUPPORTED_OPTION,
            0,
            format!(
                "precision {}: GLiNER packages run at PRECISION_MODEL or PRECISION_EXACT",
                crate::api::names::precision(other)
            ),
        )),
    }
}

fn cpu_target() -> Device {
    Device::Named(crate::device::Named { backend: "cpu", ordinal: 0 })
}

fn device_label(device: Device) -> String {
    match device {
        Device::Select => "select".into(),
        Device::Named(n) => n.to_string(),
        Device::Index(i) | Device::Position(i) => i.to_string(),
    }
}

fn load_core(
    served: &Served,
    t: &Target<'_>,
    options: &EncoderOptions,
    asked: &str,
    backend: &str,
) -> Result<LoadedPackage, LoadError> {
    let map_err = |err: turbo::status::Error| {
        let message = if err.code == turbo::status::UNSUPPORTED_OPTION && !err.message.contains(asked) {
            format!("device {asked} ({backend}): {}", err.message)
        } else {
            err.message
        };
        failure(served, t.call, err.code, err.field, message)
    };
    match t.kind {
        PackageKind::Gliner => {
            let model = Manifest::open_package_on(t.path, options).map_err(map_err)?;
            let dtype = model.compute_dtype();
            Ok(LoadedPackage::Gliner(Arc::new(model), dtype))
        }
        PackageKind::Gliner2 => {
            let model = Gliner2Relations::open_package_on(t.path, options).map_err(map_err)?;
            let dtype = model.compute_dtype();
            Ok(LoadedPackage::Gliner2(Arc::new(model), dtype))
        }
    }
}

fn load_cpu_fallback(served: &Served, t: &Target<'_>) -> Result<LoadedPackage, LoadError> {
    let invalid = |message: String| failure(served, t.call, TURBO_E_BUNDLE_INVALID, 0, message);
    match t.kind {
        PackageKind::Gliner => {
            let model = Manifest::load(t.path).map_err(invalid)?;
            Ok(LoadedPackage::Gliner(Arc::new(model), None))
        }
        PackageKind::Gliner2 => {
            let (identity, encoder) = PackageManifest::load(&t.path.join(ENCODER_SUBDIR))
                .map_err(|e| failure(served, "gliner2_encoder_load", TURBO_E_BUNDLE_INVALID, 0, e.message))?;
            let model = Gliner2Relations::load_with(
                encoder.into(),
                t.path,
                &identity.source_repository,
                &identity.source_revision,
            )
            .map_err(invalid)?;
            Ok(LoadedPackage::Gliner2(Arc::new(model), None))
        }
    }
}

fn load_on_device(
    state: &State,
    served: &Served,
    t: &Target<'_>,
    index: u32,
    asked: &str,
) -> Result<(LoadedPackage, Placement), LoadError> {
    let rt = state.runtime().map_err(|f| LoadError {
        model: served.name.clone(),
        call: "turbo_runtime_create",
        failure: f,
        fields: &[],
    })?;
    let info = rt.device_info(index).map_err(|f| LoadError {
        model: served.name.clone(),
        call: "turbo_runtime_device_info",
        failure: f,
        fields: &[],
    })?;
    let backend = crate::api::field(&info.backend);
    let loaded = if t.has_core {
        let options = EncoderOptions {
            device: turbo_analysis_embed::Device::Index(index),
            precision: t.precision,
            max_seq: served.config.max_seq,
            ..EncoderOptions::default()
        };
        load_core(served, t, &options, asked, &backend)?
    } else if info.kind == turbo::TURBO_DEVICE_CPU {
        load_cpu_fallback(served, t)?
    } else {
        return Err(failure(
            served,
            t.call,
            TURBO_E_UNSUPPORTED_OPTION,
            0,
            format!(
                "device {asked} ({backend} {}): package has no {CORE_BUNDLE_SUBDIR} artifact for {backend}",
                crate::api::field(&info.name)
            ),
        ));
    };
    let dtype = match &loaded {
        LoadedPackage::Gliner(_, d) | LoadedPackage::Gliner2(_, d) => d.unwrap_or(turbo::TURBO_DTYPE_F32),
    };
    let placement = Placement::from_runtime(index, &info, served.config.precision, dtype).map_err(|f| LoadError {
        model: served.name.clone(),
        call: "turbo_runtime_device_info",
        failure: f,
        fields: &[],
    })?;
    Ok((loaded, placement))
}

pub(crate) fn is_loaded(served: &Served) -> bool {
    served.loaded.get().is_some() || served.gliner.get().is_some() || served.relations.get().is_some()
}

pub(super) fn load(state: &State, served: &Arc<Served>) -> Result<bool, LoadError> {
    let path = Path::new(&served.config.bundle);
    let (kind, call) = if path.join("gliner.json").is_file() {
        (PackageKind::Gliner, "gliner_load")
    } else if path.join("added_tokens.json").is_file() && path.join("encoder/deberta.json").is_file() {
        (PackageKind::Gliner2, "gliner2_load")
    } else {
        return Ok(false);
    };
    let target = Target {
        path,
        kind,
        call,
        has_core: path.join(CORE_BUNDLE_SUBDIR).exists() || path.join(ENCODER_SEAL_FILE).is_file(),
        precision: check_precision(served, call)?,
    };
    let rt = state.runtime().map_err(|f| LoadError {
        model: served.name.clone(),
        call: "turbo_runtime_create",
        failure: f,
        fields: &[],
    })?;
    let fail = |c, f| LoadError { model: served.name.clone(), call: c, failure: f, fields: &[] };

    let (loaded, placement) = match served.config.device {
        Device::Select => {
            let gpu_attempt = if target.has_core {
                match crate::device::resolve(rt, Device::Select, turbo::TURBO_TASK_EMBED) {
                    Ok(gpu_idx) => Some(load_on_device(state, served, &target, gpu_idx, "select")),
                    Err(_) => None,
                }
            } else {
                None
            };
            match gpu_attempt {
                Some(Ok(ok)) => ok,
                Some(Err(err))
                    if matches!(
                        err.failure.code,
                        TURBO_E_UNSUPPORTED_OPTION | TURBO_E_BUNDLE_NO_ARTIFACT | TURBO_E_UNSUPPORTED
                    ) =>
                {
                    let cpu_idx = crate::device::resolve(rt, cpu_target(), 0).map_err(|f| fail(call, f))?;
                    load_on_device(state, served, &target, cpu_idx, "select")?
                }
                Some(Err(err)) => return Err(err),
                None => {
                    let cpu_idx = crate::device::resolve(rt, cpu_target(), 0).map_err(|f| fail(call, f))?;
                    load_on_device(state, served, &target, cpu_idx, "select")?
                }
            }
        }
        other => {
            let index = crate::device::resolve(rt, other, turbo::TURBO_TASK_EMBED).map_err(|f| fail(call, f))?;
            let asked = device_label(other);
            load_on_device(state, served, &target, index, &asked)?
        }
    };

    let _ = served.placement.set(placement);
    match loaded {
        LoadedPackage::Gliner(model, _) => {
            let _ = served.gliner.set(model);
        }
        LoadedPackage::Gliner2(model, _) => {
            let _ = served.relations.set(model);
        }
    }
    state.notify_health();
    Ok(true)
}
