//! `ModelMetadata`, read-back per-part placement (`ExecutionParts`),
//! relation session `max_seq`, and device metrics/logging for GLiNER and
//! GLiNER2 packages (#2916).

#![cfg(feature = "full")]

#[path = "common/mod.rs"]
mod common;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2_fixture;
#[path = "gliner_progressive/fixture.rs"]
mod gliner_fixture;
#[path = "glirel_progressive/fixture.rs"]
mod glirel_fixture;

use std::fs;
use std::path::{Path, PathBuf};

use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo::deberta::package::PackageManifest;
use turbo_kserve::api::{Runtime, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_STATE, field, version};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, DeviceBackend, DeviceKind, DeviceName, ExecutionParts, OpenSpanSchema,
};
use turbo_kserve::proto::{ModelInferRequest, ModelMetadataRequest};
use turbo_kserve::{Serve, Server};
use turbo_scratch::Scratch;

use common::{cpu, load_req, serve};

fn device_available(backend: &str) -> Option<(u32, u32, String)> {
    let rt = Runtime::create().ok()?;
    (0..rt.device_count().ok()?).find_map(|i| {
        let d = rt.device_info(i).ok()?;
        (field(&d.backend) == backend).then(|| (i, d.ordinal, field(&d.name)))
    })
}

fn gliner2_with_max_sequence(max_sequence: u32) -> (Scratch, PathBuf) {
    let dir =
        Scratch::at(std::env::temp_dir().join(format!("turbo-gliner2-maxseq-{max_sequence}-{}", std::process::id())));
    let src = gliner2_fixture::package();
    fs::create_dir_all(dir.join("encoder")).unwrap();
    for name in ["config.json", "added_tokens.json", "model.safetensors", "spm.model", "encoder/weights.safetensors"] {
        fs::copy(src.join(name), dir.join(name)).unwrap();
    }
    let mut enc: PackageManifest =
        serde_json::from_slice(&fs::read(src.join("encoder/deberta.json")).unwrap()).unwrap();
    enc.config.max_sequence = max_sequence as usize;
    fs::write(dir.join("encoder/deberta.json"), serde_json::to_vec(&enc).unwrap()).unwrap();
    let weights = fs::read(dir.join("encoder/weights.safetensors")).unwrap();
    let spm = fs::read(dir.join("spm.model")).unwrap();
    turbo_bundle::deberta::write_core_bundle(
        &enc.config,
        &weights,
        &spm,
        (&enc.source_repository, &enc.source_revision, &enc.source_license),
        &dir,
    )
    .unwrap();
    let path = dir.path().to_path_buf();
    (dir, path)
}

fn assert_parts_match_props(props: &std::collections::HashMap<String, String>, parts: &ExecutionParts) {
    let enc = parts.encoder.as_ref().unwrap();
    let rec = parts.recurrent.as_ref().unwrap();
    let heads = parts.heads.as_ref().unwrap();
    let fmt = |d: &DeviceName| {
        let b = match DeviceBackend::try_from(d.backend).unwrap() {
            DeviceBackend::Cpu => "cpu",
            DeviceBackend::Cuda => "cuda",
            DeviceBackend::Levelzero => "levelzero",
            DeviceBackend::Metal => "metal",
            DeviceBackend::Hailo => "hailo",
            DeviceBackend::Npu => "npu",
            DeviceBackend::Unspecified => "unspecified",
        };
        format!("{b}:{}", d.ordinal)
    };
    assert_eq!(props.get("execution.parts.encoder").map(String::as_str), Some(fmt(enc).as_str()));
    assert_eq!(props.get("execution.parts.recurrent").map(String::as_str), Some(fmt(rec).as_str()));
    assert_eq!(props.get("execution.parts.heads").map(String::as_str), Some(fmt(heads).as_str()));
}

struct PackageExpectation<'a> {
    name: &'a str,
    pkg_path: &'a Path,
    device_name: Option<DeviceName>,
    select: bool,
    want_backend: DeviceBackend,
    want_kind: DeviceKind,
    want_device_name: &'a str,
    want_parts: ExecutionParts,
    want_task: &'a str,
}

async fn check_package_placement(exp: PackageExpectation<'_>) {
    let (s, mut analysis) = serve().await;
    let mut kserve = GrpcInferenceServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let mut req = load_req(exp.name, exp.pkg_path.to_str().unwrap(), 1, turbo::TURBO_PRECISION_MODEL);
    req.device_name = exp.device_name;
    req.select_device = exp.select;
    let load_resp = analysis.load_bundle(req).await.unwrap().into_inner();
    let cap = load_resp.capabilities.unwrap();
    let exec = cap.execution.clone().expect("Capabilities execution populated");
    assert_eq!(exec.backend, exp.want_backend as i32);
    assert_eq!(exec.kind, exp.want_kind as i32);
    assert_eq!(exec.device_name, exp.want_device_name);
    assert_eq!(exec.parts.as_ref(), Some(&exp.want_parts));

    let meta = kserve
        .model_metadata(ModelMetadataRequest { name: exp.name.into(), version: String::new() })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(meta.name, exp.name);
    assert!(!meta.versions.is_empty());
    assert!(meta.inputs.is_empty() && meta.outputs.is_empty());
    let inference_error = kserve
        .model_infer(ModelInferRequest {
            model_name: exp.name.into(),
            model_version: meta.versions[0].clone(),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(inference_error.code(), Code::FailedPrecondition);
    assert!(inference_error.message().contains("TURBO_E_INVALID_STATE"));
    let want_kind_prop = match exp.want_kind {
        DeviceKind::Cpu => "DEVICE_CPU",
        DeviceKind::Gpu => "DEVICE_GPU",
        _ => unreachable!("unexpected kind in test"),
    };
    assert_eq!(meta.properties.get("model_info.task").map(String::as_str), Some(exp.want_task));
    assert_eq!(meta.properties.get("device_info.name").map(String::as_str), Some(exp.want_device_name));
    assert_eq!(meta.properties.get("device_info.kind").map(String::as_str), Some(want_kind_prop));
    assert_eq!(meta.properties.get("execution.device_name").map(String::as_str), Some(exp.want_device_name));
    assert_eq!(
        meta.properties.get("session_info.max_seq").map(String::as_str),
        Some(cap.context_limit.to_string().as_str())
    );
    assert_parts_match_props(&meta.properties, &exp.want_parts);

    // Exact version passes; unknown version is rejected with NOT_FOUND.
    kserve
        .model_metadata(ModelMetadataRequest { name: exp.name.into(), version: meta.versions[0].clone() })
        .await
        .unwrap();
    let err = kserve
        .model_metadata(ModelMetadataRequest { name: exp.name.into(), version: "wrong-rev".into() })
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::NotFound);
    assert!(err.message().contains("TURBO_E_BUNDLE_NOT_FOUND"), "{err:?}");
    assert_eq!(
        err.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
        Some(TURBO_E_BUNDLE_NOT_FOUND.to_string().as_str())
    );

    if exp.want_task == "TASK_OPEN_SPAN" {
        let mut stream = analysis
            .analyze_document_progressive(AnalyzePipelineRequest {
                doc_id: format!("{}-smoke", exp.name),
                text: "Alice met Bob in Berlin.".into(),
                model: exp.name.into(),
                steps: vec![
                    "turbo-sentdetect:rules".into(),
                    "turbo-tokenize:uax29-untyped".into(),
                    "turbo:subwords".into(),
                    "turbo:gliner".into(),
                ],
                open_span: Some(OpenSpanSchema {
                    labels: vec!["person".into(), "location".into()],
                    threshold: Some(0.0),
                    nested: false,
                    prompts: Vec::new(),
                    token_windows: false,
                    verify_english_mentions: false,
                    ensemble: None,
                }),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let mut completed = false;
        while let Some(ev) = stream.next().await {
            if let Some(Event::Complete(_)) = ev.unwrap().event {
                completed = true;
            }
        }
        assert!(completed, "{}: turbo:gliner step did not complete", exp.name);
    }

    s.stop().await;
}

#[tokio::test]
async fn model_metadata_and_placement_on_cpu_and_cuda_devices() {
    let rt = Runtime::create().unwrap();
    let cpu_info = rt.device_info(cpu()).unwrap();
    let cpu_name = field(&cpu_info.name);
    let cpu_part = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
    let cpu_parts = ExecutionParts { encoder: cpu_part, recurrent: cpu_part, heads: cpu_part };

    check_package_placement(PackageExpectation {
        name: "gliner-cpu-core",
        pkg_path: &gliner_fixture::package_with_core(),
        device_name: cpu_part,
        select: false,
        want_backend: DeviceBackend::Cpu,
        want_kind: DeviceKind::Cpu,
        want_device_name: &cpu_name,
        want_parts: cpu_parts,
        want_task: "TASK_OPEN_SPAN",
    })
    .await;

    check_package_placement(PackageExpectation {
        name: "gliner2-cpu-core",
        pkg_path: &gliner2_fixture::package_with_core(),
        device_name: cpu_part,
        select: false,
        want_backend: DeviceBackend::Cpu,
        want_kind: DeviceKind::Cpu,
        want_device_name: &cpu_name,
        want_parts: cpu_parts,
        want_task: "TASK_RELATION",
    })
    .await;

    check_package_placement(PackageExpectation {
        name: "glirel-cpu-core",
        pkg_path: &glirel_fixture::package_with_core(),
        device_name: cpu_part,
        select: false,
        want_backend: DeviceBackend::Cpu,
        want_kind: DeviceKind::Cpu,
        want_device_name: &cpu_name,
        want_parts: cpu_parts,
        want_task: "TASK_RELATION",
    })
    .await;

    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    if let Some((_, ord, cuda_name)) = device_available("cuda") {
        let cuda_part = Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: ord });
        let cuda_parts = ExecutionParts { encoder: cuda_part, recurrent: cuda_part, heads: cuda_part };
        // GLiNER: encoder, BiLSTM recurrent, and projection/span heads all on CUDA.
        check_package_placement(PackageExpectation {
            name: "gliner-cuda",
            pkg_path: &gliner_fixture::package_with_core(),
            device_name: cuda_part,
            select: false,
            want_backend: DeviceBackend::Cuda,
            want_kind: DeviceKind::Gpu,
            want_device_name: &cuda_name,
            want_parts: cuda_parts,
            want_task: "TASK_OPEN_SPAN",
        })
        .await;
        // GLiNER2: encoder, count GRU / query transformer, and span heads all on CUDA.
        check_package_placement(PackageExpectation {
            name: "gliner2-cuda",
            pkg_path: &gliner2_fixture::package_with_core(),
            device_name: cuda_part,
            select: false,
            want_backend: DeviceBackend::Cuda,
            want_kind: DeviceKind::Gpu,
            want_device_name: &cuda_name,
            want_parts: cuda_parts,
            want_task: "TASK_RELATION",
        })
        .await;
        // GLiREL: encoder, word BiLSTM and span-marker/pair heads all on CUDA.
        check_package_placement(PackageExpectation {
            name: "glirel-cuda",
            pkg_path: &glirel_fixture::package_with_core(),
            device_name: cuda_part,
            select: false,
            want_backend: DeviceBackend::Cuda,
            want_kind: DeviceKind::Gpu,
            want_device_name: &cuda_name,
            want_parts: cuda_parts,
            want_task: "TASK_RELATION",
        })
        .await;
    } else if req_cuda {
        panic!("TURBO_TEST_REQUIRE_CUDA set but no CUDA device listed ({})", version());
    }

    let req_l0 = std::env::var("TURBO_TEST_REQUIRE_LEVELZERO").is_ok_and(|v| !v.is_empty() && v != "0");
    if let Some((_, ord, l0_name)) = device_available("levelzero") {
        let l0_part = Some(DeviceName { backend: DeviceBackend::Levelzero as i32, ordinal: ord });
        // GLiNER: encoder and word BiLSTM on Level Zero, heads on CPU.
        check_package_placement(PackageExpectation {
            name: "gliner-levelzero",
            pkg_path: &gliner_fixture::package_with_core(),
            device_name: l0_part,
            select: false,
            want_backend: DeviceBackend::Levelzero,
            want_kind: DeviceKind::Gpu,
            want_device_name: &l0_name,
            want_parts: ExecutionParts { encoder: l0_part, recurrent: l0_part, heads: cpu_part },
            want_task: "TASK_OPEN_SPAN",
        })
        .await;
        // GLiNER2: encoder on Level Zero, count GRU and span heads on CPU.
        check_package_placement(PackageExpectation {
            name: "gliner2-levelzero",
            pkg_path: &gliner2_fixture::package_with_core(),
            device_name: l0_part,
            select: false,
            want_backend: DeviceBackend::Levelzero,
            want_kind: DeviceKind::Gpu,
            want_device_name: &l0_name,
            want_parts: ExecutionParts { encoder: l0_part, recurrent: cpu_part, heads: cpu_part },
            want_task: "TASK_RELATION",
        })
        .await;
        // GLiREL: encoder and word BiLSTM on Level Zero, span/pair heads on CPU.
        check_package_placement(PackageExpectation {
            name: "glirel-levelzero",
            pkg_path: &glirel_fixture::package_with_core(),
            device_name: l0_part,
            select: false,
            want_backend: DeviceBackend::Levelzero,
            want_kind: DeviceKind::Gpu,
            want_device_name: &l0_name,
            want_parts: ExecutionParts { encoder: l0_part, recurrent: l0_part, heads: cpu_part },
            want_task: "TASK_RELATION",
        })
        .await;
    } else if req_l0 {
        panic!("TURBO_TEST_REQUIRE_LEVELZERO set but no Level Zero device listed ({})", version());
    }
}

#[tokio::test]
async fn select_mode_and_unloaded_metadata_read_back_real_device_state() {
    let pkg = gliner_fixture::package_with_core();
    let rt = Runtime::create().unwrap();
    let cfg = ModelConfig {
        name: Some("selected".into()),
        bundle: pkg.to_str().unwrap().into(),
        device: Device::Select,
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![cfg], MAX, Serve::default()).await.unwrap();
    let mut kserve = GrpcInferenceServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();

    // Before load, ModelMetadata refuses with TURBO_E_INVALID_STATE.
    let err = kserve
        .model_metadata(ModelMetadataRequest { name: "selected".into(), version: String::new() })
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("TURBO_E_INVALID_STATE"), "{err:?}");
    assert_eq!(
        err.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
        Some(TURBO_E_INVALID_STATE.to_string().as_str())
    );

    s.load().await.unwrap();
    let mut analysis = turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient::connect(format!(
        "http://{}",
        s.local_addr()
    ))
    .await
    .unwrap();
    let caps = analysis.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let exec = caps.bundles[0].execution.clone().unwrap();
    let matching_runtime = (0..rt.device_count().unwrap())
        .map(|i| rt.device_info(i).unwrap())
        .find(|d| field(&d.name) == exec.device_name && d.ordinal == exec.ordinal);
    assert!(matching_runtime.is_some(), "Capabilities device {:?} not found in runtime", exec);

    let meta = kserve
        .model_metadata(ModelMetadataRequest { name: "selected".into(), version: String::new() })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(meta.properties.get("execution.device_name"), Some(&exec.device_name));
    assert_parts_match_props(&meta.properties, exec.parts.as_ref().unwrap());
    s.stop().await;
}

#[tokio::test]
async fn relation_package_reports_session_max_seq_instead_of_constant_512() {
    let (_guard, pkg_path) = gliner2_with_max_sequence(512);
    let (s, mut analysis) = serve().await;
    let mut kserve = GrpcInferenceServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();

    for (name, max_seq, want) in [("rel-256", 256u32, 256u32), ("rel-512", 0u32, 512u32)] {
        let mut req = load_req(name, pkg_path.to_str().unwrap(), 1, 0);
        req.max_seq = max_seq;
        req.device_name = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
        let loaded = analysis.load_bundle(req).await.unwrap().into_inner().capabilities.unwrap();
        assert_eq!(loaded.context_limit, want, "{name}");
        assert_eq!(loaded.schema.unwrap().max_prompt_subwords, want, "{name}");

        let caps = analysis.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
        let listed = caps.bundles.iter().find(|b| b.name == name).unwrap();
        assert_eq!(listed.context_limit, want, "{name}");
        assert_eq!(listed.schema.as_ref().unwrap().max_prompt_subwords, want, "{name}");

        let meta = kserve
            .model_metadata(ModelMetadataRequest { name: name.into(), version: String::new() })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(meta.properties.get("model_info.max_seq").map(String::as_str), Some("512"), "{name}");
        assert_eq!(meta.properties.get("session_info.max_seq").map(String::as_str), Some(want.to_string().as_str()));
    }
    s.stop().await;
}

#[tokio::test]
async fn package_metrics_count_loaded_packages_and_only_real_sessions() {
    let pkg = gliner_fixture::package_with_core();
    let cpu_idx = cpu();
    let cfg = ModelConfig {
        name: Some("gliner-metrics".into()),
        bundle: pkg.to_str().unwrap().into(),
        device: Device::Index(cpu_idx),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let native = ModelConfig {
        name: Some("gliner-native".into()),
        bundle: gliner_fixture::package().to_str().unwrap().into(),
        ..cfg.clone()
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![cfg, native], MAX, Serve::default()).await.unwrap();
    s.load().await.unwrap();
    let rendered = s.metrics();
    assert!(
        rendered.lines().any(|l| l == "turbo_kserve_loaded_bundles 2"),
        "expected GLiNER package counted in loaded_bundles:\n{rendered}"
    );
    let idle_line = format!("turbo_kserve_device_idle_sessions{{device=\"{cpu_idx}\",backend=\"cpu\",kind=\"cpu\"}} 1");
    assert!(rendered.lines().any(|l| l == idle_line), "missing {idle_line} in:\n{rendered}");
    let queue_line = format!("turbo_kserve_device_queue_depth{{device=\"{cpu_idx}\",backend=\"cpu\",kind=\"cpu\"}} 0");
    assert!(rendered.lines().any(|l| l == queue_line), "missing {queue_line} in:\n{rendered}");
    s.stop().await;
}
