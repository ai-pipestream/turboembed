use std::path::Path;
use std::sync::Arc;

use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, PackageManifest};
use turbo_analysis_embed::{EncoderOptions, Precision};
use turbo_gliner::package::Manifest;
use turbo_relation::{Gliner2Relations, GlirelRelations};

use super::{LoadError, RelationPackage, Served, State};
use crate::api::{
    Failure, TURBO_E_BUNDLE_INVALID, TURBO_E_BUNDLE_NO_ARTIFACT, TURBO_E_UNSUPPORTED, TURBO_E_UNSUPPORTED_OPTION,
};
use crate::capabilities::Placement;
use crate::config::Device;
use crate::priority::PackageLanes;

use super::PackageKind;

enum LoadedPackage {
    Gliner(Arc<turbo_gliner::Model>),
    Relations(RelationPackage),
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

fn check_precision(
    served: &Served,
    kind: PackageKind,
    call: &'static str,
    has_core: bool,
) -> Result<Precision, LoadError> {
    match served.config.precision {
        turbo::TURBO_PRECISION_MODEL => Ok(Precision::Model),
        turbo::TURBO_PRECISION_EXACT => Ok(Precision::Exact),
        turbo::TURBO_PRECISION_FASTEST if has_core => Ok(Precision::Fastest),
        turbo::TURBO_PRECISION_FASTEST => Err(failure(
            served,
            call,
            TURBO_E_UNSUPPORTED_OPTION,
            3,
            format!(
                "precision PRECISION_FASTEST: {} packages without encoder-bundle run on the CPU encoder at \
                 PRECISION_MODEL or PRECISION_EXACT",
                kind.label()
            ),
        )),
        other => Err(failure(
            served,
            call,
            TURBO_E_UNSUPPORTED_OPTION,
            3,
            format!(
                "precision {}: {} packages run at PRECISION_MODEL, PRECISION_EXACT, or PRECISION_FASTEST",
                crate::api::names::precision(other),
                kind.label()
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
    metrics: &Arc<crate::metrics::Metrics>,
    t: &Target<'_>,
    options: &EncoderOptions,
    asked: &str,
    backend: &str,
) -> Result<(LoadedPackage, Arc<PackageLanes>), LoadError> {
    let map_err = |err: turbo::status::Error| {
        let message = if err.code == turbo::status::UNSUPPORTED_OPTION && !err.message.contains(asked) {
            format!("device {asked} ({backend}): {}", err.message)
        } else {
            err.message
        };
        failure(served, t.call, err.code, err.field, message)
    };
    // The model's sessions, as for a bundle: the package is loaded once and
    // each call takes one of them, so that many calls encode at once. A
    // call's encoder run asks the package's lanes for its session, as an
    // embedding call asks its model's pool (`PackageLanes`).
    let sessions = served.config.sessions;
    let lanes = |open: usize| {
        // A reload's replacement keeps the series of the load it replaces.
        let series = served.staged.as_ref().and_then(|s| s.series.clone()).unwrap_or_default();
        PackageLanes::new(open, series, Arc::clone(metrics))
    };
    match t.kind {
        PackageKind::Gliner => {
            let model = Manifest::open_package_on(t.path, options).and_then(|m| m.with_sessions(sessions));
            let model = model.map_err(map_err)?;
            let lanes = lanes(model.encoder_session_statuses().len());
            Ok((LoadedPackage::Gliner(Arc::new(model.with_run_gate(lanes.clone()))), lanes))
        }
        PackageKind::Gliner2 => {
            let model = Gliner2Relations::open_package_on(t.path, options).and_then(|m| m.with_sessions(sessions));
            let model = model.map_err(map_err)?;
            let lanes = lanes(model.encoder_session_statuses().len());
            Ok((
                LoadedPackage::Relations(RelationPackage::Gliner2(Arc::new(model.with_run_gate(lanes.clone())))),
                lanes,
            ))
        }
        PackageKind::Glirel => {
            let model = GlirelRelations::open_package_on(t.path, options).and_then(|m| m.with_sessions(sessions));
            let model = model.map_err(map_err)?;
            let lanes = lanes(model.encoder_session_statuses().len());
            Ok((LoadedPackage::Relations(RelationPackage::Glirel(Arc::new(model.with_run_gate(lanes.clone())))), lanes))
        }
    }
}

/// A relation call is one text, one row: a relation package's sessions take
/// one row a run, and a larger `max_batch` is refused, not ignored.
fn check_max_batch(served: &Served, t: &Target<'_>) -> Result<(), LoadError> {
    match (t.kind, served.config.max_batch) {
        (PackageKind::Gliner, _) | (PackageKind::Gliner2 | PackageKind::Glirel, 0 | 1) => Ok(()),
        (kind, asked) => Err(LoadError {
            model: served.name.clone(),
            call: t.call,
            failure: Failure::new(
                TURBO_E_UNSUPPORTED_OPTION,
                1,
                format!(
                    "max_batch {asked}: a {} relation call is one row, so its sessions take one row a run",
                    kind.label()
                ),
            ),
            fields: &[],
        }),
    }
}

fn load_cpu_fallback(served: &Served, t: &Target<'_>) -> Result<LoadedPackage, LoadError> {
    let invalid = |message: String| failure(served, t.call, TURBO_E_BUNDLE_INVALID, 0, message);
    match t.kind {
        PackageKind::Gliner => {
            let model = Manifest::load(t.path).map_err(invalid)?;
            Ok(LoadedPackage::Gliner(Arc::new(model)))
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
            Ok(LoadedPackage::Relations(RelationPackage::Gliner2(Arc::new(model))))
        }
        PackageKind::Glirel => {
            let model = GlirelRelations::load(t.path, &t.path.join("spm.model")).map_err(invalid)?;
            Ok(LoadedPackage::Relations(RelationPackage::Glirel(Arc::new(model))))
        }
    }
}

fn load_on_device(
    state: &State,
    served: &Served,
    t: &Target<'_>,
    index: u32,
    asked: &str,
) -> Result<(LoadedPackage, Option<Arc<PackageLanes>>, Placement), LoadError> {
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
    if t.precision == Precision::Fastest && !matches!(backend.as_str(), "cuda" | "levelzero") {
        return Err(failure(
            served,
            t.call,
            TURBO_E_UNSUPPORTED_OPTION,
            3,
            format!(
                "device {asked} ({backend}): precision PRECISION_FASTEST: {} packages run at PRECISION_FASTEST \
                 on cuda and levelzero alone; {backend} has no F16 DeBERTa-v2 encoder enabled (use PRECISION_MODEL or \
                 PRECISION_EXACT)",
                t.kind.label()
            ),
        ));
    }
    let (loaded, lanes) = if t.has_core {
        let options = EncoderOptions {
            device: turbo_analysis_embed::Device::Index(index),
            precision: t.precision,
            max_batch: served.config.max_batch,
            max_seq: served.config.max_seq,
            ..EncoderOptions::default()
        };
        let (loaded, lanes) = load_core(served, &state.metrics, t, &options, asked, &backend)?;
        (loaded, Some(lanes))
    } else if info.kind == turbo::TURBO_DEVICE_CPU {
        // The CPU encoder itself holds no session, so nothing waits for one.
        (load_cpu_fallback(served, t)?, None)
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
    let read_back = match &loaded {
        LoadedPackage::Gliner(model) => Placement::from_gliner(rt, model, served.config.precision),
        LoadedPackage::Relations(model) => Placement::from_relation(
            rt,
            model.session_placement(),
            model.recurrent_device(),
            model.heads_device(),
            served.config.precision,
        ),
    };
    let placement = placement_result(&served.name, read_back)?;
    Ok((loaded, lanes, placement))
}

fn placement_result(model: &str, placement: crate::api::Result<Placement>) -> Result<Placement, LoadError> {
    placement.map_err(|failure| LoadError {
        model: model.to_owned(),
        call: "package placement validation",
        failure,
        fields: &[],
    })
}

fn ranked_accelerators(rt: &crate::api::Runtime, precision: u32) -> crate::api::Result<Vec<u32>> {
    let mut devices = Vec::new();
    for index in 0..rt.device_count()? {
        if rt.device_info(index)?.kind != turbo::TURBO_DEVICE_CPU {
            let cap = rt.capability(index, turbo::TURBO_TASK_EMBED, precision)?;
            if cap.status != turbo::backend::TURBO_CAP_UNSUPPORTED {
                devices.push((index, cap));
            }
        }
    }
    devices.sort_by(|(_, a), (_, b)| {
        use std::cmp::Ordering;
        if turbo::ranks_above(a, b) {
            Ordering::Less
        } else if turbo::ranks_above(b, a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    Ok(devices.into_iter().map(|(index, _)| index).collect())
}

fn first_supported<T>(
    devices: Vec<u32>,
    mut load: impl FnMut(u32) -> Result<T, LoadError>,
) -> Result<Option<T>, LoadError> {
    for index in devices {
        match load(index) {
            Ok(loaded) => return Ok(Some(loaded)),
            Err(err)
                if matches!(
                    err.failure.code,
                    TURBO_E_UNSUPPORTED_OPTION | TURBO_E_BUNDLE_NO_ARTIFACT | TURBO_E_UNSUPPORTED
                ) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

pub(crate) fn is_loaded(served: &Served) -> bool {
    served.loaded.get().is_some() || served.gliner.get().is_some() || served.relations.get().is_some()
}

pub(super) fn load(state: &State, served: &Arc<Served>) -> Result<bool, LoadError> {
    let path = Path::new(&served.config.bundle);
    let Some(kind) = PackageKind::at(path) else { return Ok(false) };
    let call = match kind {
        PackageKind::Gliner => "gliner_load",
        PackageKind::Gliner2 => "gliner2_load",
        PackageKind::Glirel => "glirel_load",
    };
    // A load the server makes itself (`served.load_user` is None) checks
    // the package's licences for the server's start user (`--catalog-user`,
    // else `$USER`), recording or admitting missing terms under
    // `--accept-terms` (the start only, not a config reload). `LoadBundle`
    // checks the request's `user` and `accept_licences` ahead of the load.
    if served.load_user.is_none() {
        let yes = crate::catalog::Yes::start(state.startup_catalog_user().unwrap_or(""), state.startup_accept_terms());
        crate::catalog::check_load(&state.licence_store(), &served.config.bundle, &yes).map_err(|r| LoadError {
            model: served.name.clone(),
            call,
            failure: r.failure,
            fields: &[],
        })?;
    }
    let has_core = path.join(CORE_BUNDLE_SUBDIR).exists() || path.join(ENCODER_SEAL_FILE).is_file();
    let target = Target { path, kind, call, has_core, precision: check_precision(served, kind, call, has_core)? };
    check_max_batch(served, &target)?;
    let rt = state.runtime().map_err(|f| LoadError {
        model: served.name.clone(),
        call: "turbo_runtime_create",
        failure: f,
        fields: &[],
    })?;
    let fail = |c, f| LoadError { model: served.name.clone(), call: c, failure: f, fields: &[] };

    let (loaded, lanes, placement) = match served.config.device {
        Device::Select => {
            let accelerators = if target.has_core {
                ranked_accelerators(rt, served.config.precision).map_err(|f| fail(call, f))?
            } else {
                Vec::new()
            };
            match first_supported(accelerators, |index| load_on_device(state, served, &target, index, "select"))? {
                Some(loaded) => loaded,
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
    if let Some(lanes) = lanes {
        let _ = served.package_lanes.set(lanes);
    }
    match loaded {
        LoadedPackage::Gliner(model) => {
            let _ = served.gliner.set(model);
        }
        LoadedPackage::Relations(model) => {
            let _ = served.relations.set(model);
        }
    }
    state.notify_health();
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_core_device_kind_is_a_placement_validation_error() {
        let rt = crate::api::Runtime::create().unwrap();
        let session = turbo_analysis_embed::SessionPlacement {
            device_index: 0,
            backend: "cpu".into(),
            kind: u32::MAX,
            ordinal: 0,
            device_name: "fixture".into(),
            precision: turbo::TURBO_PRECISION_MODEL,
            compute_dtype: turbo::TURBO_DTYPE_F32,
            max_seq: 32,
        };
        let result = Placement::from_relation(
            &rt,
            Some(&session),
            turbo::device::Device::Cpu,
            turbo::device::Device::Cpu,
            session.precision,
        );
        let err = placement_result("fixture", result).unwrap_err();
        let rpc = err.to_status();
        assert_eq!(rpc.code(), tonic::Code::Internal);
        assert_eq!(err.failure.code, crate::api::TURBO_E_INTERNAL);
        assert!(rpc.message().contains("package placement validation: unknown runtime device kind"));
        assert!(err.to_string().contains("package placement validation"));
    }

    fn refused(code: i32) -> LoadError {
        LoadError {
            model: "fixture".into(),
            call: "load",
            failure: Failure::new(code, 0, "fixture refusal"),
            fields: &[],
        }
    }

    #[test]
    fn select_uses_the_next_accelerator_after_an_artifact_miss() {
        let mut attempted = Vec::new();
        let selected = first_supported(vec![2, 0, 1], |index| {
            attempted.push(index);
            if index == 2 { Err(refused(TURBO_E_BUNDLE_NO_ARTIFACT)) } else { Ok(index) }
        });
        assert_eq!(selected.unwrap(), Some(0));
        assert_eq!(attempted, [2, 0]);
    }

    #[test]
    fn select_returns_hard_errors_without_trying_another_device() {
        use crate::api::{TURBO_E_DEVICE_UNAVAILABLE, TURBO_E_OUT_OF_MEMORY, TURBO_E_RUNTIME};

        for code in [TURBO_E_BUNDLE_INVALID, TURBO_E_OUT_OF_MEMORY, TURBO_E_DEVICE_UNAVAILABLE, TURBO_E_RUNTIME] {
            let result = first_supported(vec![2, 0], |index| {
                assert_eq!(index, 2);
                Err::<(), _>(refused(code))
            });
            assert_eq!(result.unwrap_err().failure.code, code);
        }
    }

    #[test]
    fn select_allows_cpu_fallback_when_no_accelerator_supports_the_package() {
        // Each code the guide calls an unsupported request or a missing
        // artifact moves on to the next candidate, and then to the CPU.
        for code in [TURBO_E_UNSUPPORTED_OPTION, TURBO_E_BUNDLE_NO_ARTIFACT, TURBO_E_UNSUPPORTED] {
            let mut attempted = Vec::new();
            let result = first_supported(vec![2, 0], |index| {
                attempted.push(index);
                Err::<(), _>(refused(code))
            });
            assert_eq!(result.unwrap(), None, "code {code}");
            assert_eq!(attempted, [2, 0], "code {code}");
        }
    }
}

#[cfg(test)]
#[path = "gliner_sessions_tests.rs"]
mod sessions_tests;
