use std::collections::HashMap;

use turbo_analysis::ModelRef;

use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_STATE};
use crate::capabilities::{Placement, backend_str, format_device_name};
use crate::proto::ModelMetadataResponse;
use crate::proto::model_metadata_response::TensorMetadata;
use crate::proto::result::{BundleExecution, DeviceBackend, DeviceKind, Dtype, Precision};
use crate::state::{Served, State};

use super::tensor;

fn check_version(model_name: &str, requested: &str, actual: &str) -> crate::api::Result<()> {
    if !requested.is_empty() && requested != actual {
        return Err(Failure::new(
            TURBO_E_BUNDLE_NOT_FOUND,
            0,
            format!("model {model_name} has version {actual}, not {requested}"),
        ));
    }
    Ok(())
}

fn device_kind_property(kind: i32) -> &'static str {
    match DeviceKind::try_from(kind) {
        Ok(DeviceKind::Cpu) => "DEVICE_CPU",
        Ok(DeviceKind::Gpu) => "DEVICE_GPU",
        Ok(DeviceKind::Igpu) => "DEVICE_IGPU",
        Ok(DeviceKind::Npu) => "DEVICE_NPU",
        Ok(DeviceKind::Unspecified) | Err(_) => "DEVICE_UNSPECIFIED",
    }
}

fn runtime_ref(state: &State) -> crate::api::Result<&crate::api::Runtime> {
    state.runtime.get().ok_or_else(|| Failure::new(TURBO_E_INVALID_STATE, 0, "no runtime"))
}

fn insert_execution_properties(props: &mut HashMap<String, String>, execution: &BundleExecution) {
    let backend = DeviceBackend::try_from(execution.backend).unwrap_or(DeviceBackend::Unspecified);
    let kind = DeviceKind::try_from(execution.kind).unwrap_or(DeviceKind::Unspecified);
    let precision = Precision::try_from(execution.precision).unwrap_or(Precision::Unspecified);
    let dtype = Dtype::try_from(execution.compute_dtype).unwrap_or(Dtype::Unspecified);

    props.insert("session_info.precision".into(), precision.as_str_name().into());
    props.insert("session_info.compute_dtype".into(), dtype.as_str_name().into());
    props.insert("device_info.backend".into(), backend_str(execution.backend).into());
    props.insert("device_info.kind".into(), device_kind_property(execution.kind).into());
    props.insert("device_info.ordinal".into(), execution.ordinal.to_string());
    props.insert("device_info.name".into(), execution.device_name.clone());

    props.insert("execution.backend".into(), backend.as_str_name().into());
    props.insert("execution.kind".into(), kind.as_str_name().into());
    props.insert("execution.ordinal".into(), execution.ordinal.to_string());
    props.insert("execution.device_name".into(), execution.device_name.clone());
    props.insert("execution.precision".into(), precision.as_str_name().into());
    props.insert("execution.compute_dtype".into(), dtype.as_str_name().into());

    if let Some(parts) = &execution.parts {
        if let Some(enc) = &parts.encoder {
            props.insert("execution.parts.encoder".into(), format_device_name(enc));
        }
        if let Some(rec) = &parts.recurrent {
            props.insert("execution.parts.recurrent".into(), format_device_name(rec));
        }
        if let Some(heads) = &parts.heads {
            props.insert("execution.parts.heads".into(), format_device_name(heads));
        }
    }
}

fn build_response(
    model_name: &str,
    task: &str,
    identity: &ModelRef,
    context_limit: usize,
    inputs: Vec<TensorMetadata>,
    outputs: Vec<TensorMetadata>,
    execution: &BundleExecution,
) -> ModelMetadataResponse {
    let mut properties = HashMap::from([
        ("model_info.task".into(), task.to_owned()),
        ("model_info.model_id".into(), identity.id.clone()),
        ("model_info.revision".into(), identity.revision.clone()),
        ("model_info.manifest_sha256".into(), identity.sha256.clone()),
        ("model_info.max_seq".into(), context_limit.to_string()),
        ("session_info.max_batch".into(), "1".into()),
        ("session_info.max_seq".into(), context_limit.to_string()),
    ]);
    insert_execution_properties(&mut properties, execution);
    ModelMetadataResponse {
        name: model_name.to_owned(),
        versions: vec![identity.revision.clone()],
        platform: String::new(),
        inputs,
        outputs,
        properties,
    }
}

pub(super) fn gliner(
    state: &State,
    served: &Served,
    model: &turbo_gliner::Model,
    version: &str,
) -> crate::api::Result<ModelMetadataResponse> {
    let identity = model.identity();
    check_version(&served.name, version, &identity.revision)?;
    let placement = Placement::from_gliner(runtime_ref(state)?, model)?;
    Ok(build_response(
        &served.name,
        "TASK_OPEN_SPAN",
        identity,
        model.context_limit(),
        vec![tensor("text", "BYTES", &[1]), tensor("labels", "BYTES", &[-1])],
        vec![tensor("spans", "INT32", &[-1, 2]), tensor("labels", "BYTES", &[-1]), tensor("scores", "FP32", &[-1])],
        &placement.execution,
    ))
}

pub(super) fn relations(
    state: &State,
    served: &Served,
    model: &turbo_relation::Gliner2Relations,
    version: &str,
) -> crate::api::Result<ModelMetadataResponse> {
    let identity = model.model();
    check_version(&served.name, version, &identity.revision)?;
    let placement = Placement::from_relation(runtime_ref(state)?, model.session_placement())?;
    Ok(build_response(
        &served.name,
        "TASK_RELATION",
        identity,
        model.context_limit(),
        vec![tensor("text", "BYTES", &[1]), tensor("labels", "BYTES", &[-1])],
        vec![tensor("relations", "BYTES", &[-1]), tensor("scores", "FP32", &[-1])],
        &placement.execution,
    ))
}

pub(super) fn for_served(state: &State, served: &Served, version: &str) -> crate::api::Result<ModelMetadataResponse> {
    if let Some(model) = served.gliner.get() {
        return gliner(state, served, model, version);
    }
    if let Some(model) = served.relations.get() {
        return relations(state, served, model, version);
    }
    Err(Failure::new(TURBO_E_INVALID_STATE, 0, format!("model {} is not loaded yet", served.name)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::result::{DeviceName, ExecutionParts};

    #[test]
    fn metadata_response_reflects_read_back_execution_and_parts() {
        let cuda_enc = Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: 0 });
        let cpu_part = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
        let exec = BundleExecution {
            backend: DeviceBackend::Cuda as i32,
            kind: DeviceKind::Gpu as i32,
            ordinal: 0,
            device_name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            precision: Precision::Fastest as i32,
            compute_dtype: Dtype::F16 as i32,
            parts: Some(ExecutionParts { encoder: cuda_enc, recurrent: cuda_enc, heads: cpu_part }),
        };
        let identity = ModelRef { id: "gliner-test".into(), revision: "rev-1".into(), sha256: "deadbeef".into() };
        let resp = build_response(
            "gliner",
            "TASK_OPEN_SPAN",
            &identity,
            256,
            vec![tensor("text", "BYTES", &[1])],
            vec![tensor("spans", "INT32", &[-1, 2])],
            &exec,
        );
        assert_eq!(resp.versions, vec!["rev-1"]);
        assert_eq!(resp.properties.get("device_info.kind").map(String::as_str), Some("DEVICE_GPU"));
        assert_eq!(resp.properties.get("device_info.backend").map(String::as_str), Some("cuda"));
        assert_eq!(resp.properties.get("execution.kind").map(String::as_str), Some("DEVICE_KIND_GPU"));
        assert_eq!(resp.properties.get("execution.compute_dtype").map(String::as_str), Some("DTYPE_F16"));
        assert_eq!(resp.properties.get("execution.parts.encoder").map(String::as_str), Some("cuda:0"));
        assert_eq!(resp.properties.get("execution.parts.recurrent").map(String::as_str), Some("cuda:0"));
        assert_eq!(resp.properties.get("execution.parts.heads").map(String::as_str), Some("cpu:0"));
        assert_eq!(resp.properties.get("session_info.max_seq").map(String::as_str), Some("256"));
    }

    #[test]
    fn check_version_accepts_empty_or_matching_and_rejects_mismatch() {
        assert!(check_version("m", "", "r1").is_ok());
        assert!(check_version("m", "r1", "r1").is_ok());
        let err = check_version("m", "r2", "r1").unwrap_err();
        assert_eq!(err.code, TURBO_E_BUNDLE_NOT_FOUND);
    }
}
