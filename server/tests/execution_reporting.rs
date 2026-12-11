//! Typed execution placement reporting (`#2515`):
//! - `CapabilitiesResponse.bundles[*].execution` and `LoadBundleResponse.capabilities.execution`
//!   report runtime-probed `BundleExecution` (`backend`, `kind`, `device_name`, `ordinal`,
//!   `compute_dtype`, `precision`), including CPU GLiNER/GLiNER2 packages and GPU sessions.
//! - Startup and `LoadBundle` print one structured placement line per loaded model on stderr.
//! - Prometheus device gauges (`turbo_kserve_device_*`) carry `device`, `backend`, and `kind`.
//! - `AnalyzeStream` documents with `ANALYZE_OUTPUT_DOCUMENT_GRAPH` naming a model do not count
//!   against that model's device queue gauge. Graph batches respect the load identity and batch limit.

#![cfg(feature = "full")]

mod common;
#[path = "gliner_progressive/fixture.rs"]
mod gliner;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2;

use std::time::Duration;

use common::*;
use turbo_kserve::api::{Runtime, field, version};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analyze_stream_request::Kind;
use turbo_kserve::proto::result::analyze_stream_response::Outcome;
use turbo_kserve::proto::result::{
    AnalyzeDocument, AnalyzeOutput, AnalyzeStreamRequest, BundleExecution, CapabilitiesRequest, DeviceBackend,
    DeviceKind, DeviceName, Dtype, ExecutionParts, LoadBundleRequest, Precision,
};
use turbo_kserve::{Serve, Server};

const GPU_BACKENDS: [&str; 3] = ["cuda", "levelzero", "metal"];

fn expected_execution(rt: &Runtime, device: u32, bundle: &std::path::Path, precision: u32) -> BundleExecution {
    let di = rt.device_info(device).unwrap();
    let ctx = rt.context(device).unwrap();
    let model = ctx.load(bundle.to_str().unwrap()).unwrap();
    let mut desc: turbo::turbo_session_desc = unsafe { std::mem::zeroed() };
    desc.struct_size = size_of::<turbo::turbo_session_desc>() as u32;
    desc.precision = precision;
    let session = model.session(&desc).unwrap();
    let si = session.info().unwrap();
    let backend = match field(&di.backend).as_str() {
        "cpu" => DeviceBackend::Cpu,
        "cuda" => DeviceBackend::Cuda,
        "levelzero" => DeviceBackend::Levelzero,
        "metal" => DeviceBackend::Metal,
        "hailo" => DeviceBackend::Hailo,
        "npu" => DeviceBackend::Npu,
        other => panic!("unexpected backend {other}"),
    };
    let kind = match di.kind {
        turbo::TURBO_DEVICE_CPU => DeviceKind::Cpu,
        turbo::TURBO_DEVICE_GPU => DeviceKind::Gpu,
        turbo::TURBO_DEVICE_IGPU => DeviceKind::Igpu,
        turbo::TURBO_DEVICE_NPU => DeviceKind::Npu,
        other => panic!("unexpected kind {other}"),
    };
    let dtype = match si.compute_dtype {
        turbo::TURBO_DTYPE_I8 => Dtype::I8,
        turbo::TURBO_DTYPE_U8 => Dtype::U8,
        turbo::TURBO_DTYPE_I32 => Dtype::I32,
        turbo::TURBO_DTYPE_I64 => Dtype::I64,
        turbo::TURBO_DTYPE_F16 => Dtype::F16,
        turbo::TURBO_DTYPE_BF16 => Dtype::Bf16,
        turbo::TURBO_DTYPE_F32 => Dtype::F32,
        turbo::TURBO_DTYPE_F64 => Dtype::F64,
        other => panic!("unexpected dtype {other}"),
    };
    let prec = match si.precision {
        turbo::TURBO_PRECISION_MODEL => Precision::Model,
        turbo::TURBO_PRECISION_FASTEST => Precision::Fastest,
        turbo::TURBO_PRECISION_EXACT => Precision::Exact,
        other => panic!("unexpected precision {other}"),
    };
    BundleExecution {
        backend: backend as i32,
        kind: kind as i32,
        device_name: field(&di.name),
        ordinal: di.ordinal,
        compute_dtype: dtype as i32,
        precision: prec as i32,
        parts: None,
    }
}

#[tokio::test]
async fn cpu_capabilities_and_load_bundle_report_typed_execution_including_gliner_packages() {
    let rt = Runtime::create().unwrap();
    let cpu_idx = cpu();
    let cpu_di = rt.device_info(cpu_idx).unwrap();
    let cpu_dev_name = field(&cpu_di.name);
    assert!(!cpu_dev_name.is_empty());

    let (s, mut c) = serve().await;
    let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let startup_exec = the_one_bundle(&caps).execution.clone().expect("startup execution populated");
    assert_eq!(startup_exec, expected_execution(&rt, cpu_idx, &tiny(), turbo::TURBO_PRECISION_MODEL));
    assert_eq!(startup_exec.backend, DeviceBackend::Cpu as i32);
    assert_eq!(startup_exec.kind, DeviceKind::Cpu as i32);
    assert_eq!(startup_exec.ordinal, 0);
    assert_eq!(startup_exec.precision, Precision::Model as i32);
    assert_eq!(startup_exec.compute_dtype, Dtype::F32 as i32);

    let exact_resp = c
        .load_bundle(load_req("exact-cpu", tiny().to_str().unwrap(), 1, turbo::TURBO_PRECISION_EXACT))
        .await
        .unwrap()
        .into_inner();
    let exact_exec = exact_resp.capabilities.unwrap().execution.expect("LoadBundle execution populated");
    assert_eq!(exact_exec, expected_execution(&rt, cpu_idx, &tiny(), turbo::TURBO_PRECISION_EXACT));
    assert_eq!(exact_exec.precision, Precision::Exact as i32);
    assert_eq!(exact_exec.compute_dtype, Dtype::F32 as i32);

    let cpu_part = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
    for (pkg_name, pkg_path, prec) in [
        ("gliner-cpu", gliner::package(), turbo::TURBO_PRECISION_MODEL),
        ("gliner2-cpu", gliner2::package(), turbo::TURBO_PRECISION_EXACT),
    ] {
        let mut req = load_req(pkg_name, pkg_path.to_str().unwrap(), 1, prec);
        req.device_name = None;
        req.select_device = true;
        let resp = c.load_bundle(req).await.unwrap().into_inner();
        let exec = resp.capabilities.unwrap().execution.expect("GLiNER execution populated");
        assert_eq!(
            exec,
            BundleExecution {
                backend: DeviceBackend::Cpu as i32,
                kind: DeviceKind::Cpu as i32,
                device_name: cpu_dev_name.clone(),
                ordinal: 0,
                compute_dtype: Dtype::F32 as i32,
                precision: if prec == turbo::TURBO_PRECISION_EXACT { Precision::Exact } else { Precision::Model }
                    as i32,
                parts: Some(ExecutionParts { encoder: cpu_part, recurrent: cpu_part, heads: cpu_part }),
            },
            "{pkg_name}"
        );
    }

    let mut kserve = turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient::connect(format!(
        "http://{}",
        s.local_addr()
    ))
    .await
    .unwrap();
    let metadata = kserve
        .model_metadata(turbo_kserve::proto::ModelMetadataRequest {
            name: "gliner2-cpu".into(),
            version: String::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(metadata.properties["execution.precision"], "PRECISION_EXACT");

    let listed = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.bundles.len(), 4);
    for b in &listed.bundles {
        assert!(b.execution.is_some(), "{} missing execution", b.name);
    }
    s.stop().await;
}

#[tokio::test]
async fn gpu_capabilities_load_bundle_and_metrics_report_accelerator_execution() {
    let linked = version();
    let backends: Vec<&str> =
        GPU_BACKENDS.into_iter().filter(|b| linked.split_whitespace().skip(1).any(|l| l == *b)).collect();
    if backends.is_empty() {
        println!("no GPU backend is in this build ({linked}): skipping GPU execution reporting check");
        return;
    }
    let rt = Runtime::create().unwrap();
    let cpu_idx = cpu();
    for backend in backends {
        let Some(gpu_idx) = (0..64).find(|&i| rt.device_info(i).is_ok_and(|d| field(&d.backend) == backend)) else {
            assert!(
                turbo_pins::device_skip_allowed(backend),
                "the {backend} backend is in this build and lists no device; TURBO_TEST_REQUIRE_{}=0 lets the test skip",
                backend.to_uppercase()
            );
            continue;
        };
        let gpu_di = rt.device_info(gpu_idx).unwrap();
        let proto_backend = match backend {
            "cuda" => DeviceBackend::Cuda,
            "levelzero" => DeviceBackend::Levelzero,
            "metal" => DeviceBackend::Metal,
            _ => unreachable!(),
        };
        let label_kind = match gpu_di.kind {
            turbo::TURBO_DEVICE_GPU => "gpu",
            turbo::TURBO_DEVICE_IGPU => "igpu",
            other => panic!("unexpected GPU device kind {other}"),
        };

        let gpu_cfg = ModelConfig {
            bundle: tiny().to_str().unwrap().into(),
            name: Some("gpu-model".into()),
            device: Device::Index(gpu_idx),
            precision: turbo::TURBO_PRECISION_MODEL,
            max_batch: 0,
            max_seq: 0,
            sessions: 2,
        };
        let cpu_cfg = ModelConfig {
            bundle: tiny().to_str().unwrap().into(),
            name: Some("cpu-model".into()),
            device: Device::Index(cpu_idx),
            precision: turbo::TURBO_PRECISION_MODEL,
            max_batch: 0,
            max_seq: 0,
            sessions: 1,
        };
        let s = Server::start(
            "127.0.0.1:0".parse().unwrap(),
            vec![gpu_cfg, cpu_cfg],
            MAX,
            Serve { admin: true, ..Serve::default() },
        )
        .await
        .unwrap();
        s.load().await.unwrap();
        let mut c = Analysis::connect(format!("http://{}", s.local_addr())).await.unwrap();

        let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
        let gpu_bundle = caps.bundles.iter().find(|b| b.name == "gpu-model").unwrap();
        let gpu_exec = gpu_bundle.execution.clone().expect("gpu execution populated");
        assert_eq!(gpu_exec, expected_execution(&rt, gpu_idx, &tiny(), turbo::TURBO_PRECISION_MODEL));
        assert_eq!(gpu_exec.backend, proto_backend as i32);
        assert_ne!(gpu_exec.kind, DeviceKind::Cpu as i32);
        assert!(!gpu_exec.device_name.is_empty());

        let fastest_resp = c
            .load_bundle(LoadBundleRequest {
                name: "gpu-fastest".into(),
                bundle: tiny().to_str().unwrap().into(),
                sessions: 1,
                precision: turbo::TURBO_PRECISION_FASTEST,
                device_name: Some(DeviceName { backend: proto_backend as i32, ordinal: gpu_di.ordinal }),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let fastest_exec = fastest_resp.capabilities.unwrap().execution.expect("fastest execution populated");
        assert_eq!(fastest_exec, expected_execution(&rt, gpu_idx, &tiny(), turbo::TURBO_PRECISION_FASTEST));
        assert_eq!(fastest_exec.precision, Precision::Fastest as i32);

        let held = s.hold("gpu-model").unwrap();
        let rendered = s.metrics();
        let gpu_active = format!(
            "turbo_kserve_device_active_sessions{{device=\"{gpu_idx}\",backend=\"{backend}\",kind=\"{label_kind}\"}} 1"
        );
        let gpu_idle = format!(
            "turbo_kserve_device_idle_sessions{{device=\"{gpu_idx}\",backend=\"{backend}\",kind=\"{label_kind}\"}} 2"
        );
        let cpu_idle =
            format!("turbo_kserve_device_idle_sessions{{device=\"{cpu_idx}\",backend=\"cpu\",kind=\"cpu\"}} 1");
        assert!(rendered.lines().any(|l| l == gpu_active), "missing {gpu_active} in:\n{rendered}");
        assert!(rendered.lines().any(|l| l == gpu_idle), "missing {gpu_idle} in:\n{rendered}");
        assert!(rendered.lines().any(|l| l == cpu_idle), "missing {cpu_idle} in:\n{rendered}");
        drop(held);
        s.stop().await;
    }
}

#[cfg(unix)]
#[tokio::test]
async fn binary_logs_placement_line_at_startup_and_on_load_bundle() {
    use std::io::{BufRead, BufReader};

    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let rt = Runtime::create().unwrap();
    let cpu_di = rt.device_info(cpu()).unwrap();
    let cpu_dev_name = field(&cpu_di.name);
    let model_arg = format!("bundle={},name=boot-cpu,device=cpu,sessions=1", tiny().display());
    let mut child = ChildGuard(
        std::process::Command::new(env!("CARGO_BIN_EXE_turbo-kserve"))
            .args(["--admin", "--listen", "127.0.0.1:0", "--model", &model_arg])
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut err = BufReader::new(child.0.stderr.take().unwrap());
    let mut lines = Vec::new();
    let mut addr = None;
    loop {
        let mut line = String::new();
        assert!(err.read_line(&mut line).unwrap() > 0, "server exited before ready: {lines:?}");
        let trimmed = line.trim().to_owned();
        if let Some(a) = trimmed.strip_prefix("turbo-kserve: listening on ") {
            addr = Some(a.to_owned());
        }
        let ready = trimmed == "turbo-kserve: ready";
        lines.push(trimmed);
        if ready {
            break;
        }
    }
    let want_boot = format!(
        "turbo-kserve: model boot-cpu: backend=cpu kind=cpu ordinal=0 precision=PRECISION_MODEL dtype=DTYPE_F32 device={cpu_dev_name}"
    );
    assert!(lines.iter().any(|l| l == &want_boot), "missing {want_boot:?} in {lines:#?}");
    assert!(lines.iter().all(|l| !l.contains(&tiny().display().to_string())), "bundle path leaked in {lines:#?}");

    let mut c = Analysis::connect(format!("http://{}", addr.expect("listening addr"))).await.unwrap();
    c.load_bundle(load_req("dyn-cpu", tiny().to_str().unwrap(), 1, turbo::TURBO_PRECISION_EXACT)).await.unwrap();
    drop(child);

    let want_dyn = format!(
        "turbo-kserve: model dyn-cpu: backend=cpu kind=cpu ordinal=0 precision=PRECISION_EXACT dtype=DTYPE_F32 device={cpu_dev_name}"
    );
    let mut dyn_line = String::new();
    assert!(err.read_line(&mut dyn_line).unwrap() > 0, "expected LoadBundle placement line");
    assert_eq!(dyn_line.trim(), want_dyn);
}

#[tokio::test]
async fn stream_document_graph_respects_model_batches_without_charging_device_queue() {
    let cpu_idx = cpu();
    let config = |name: &str, max_batch| ModelConfig {
        bundle: tiny().to_str().unwrap().into(),
        name: Some(name.into()),
        device: Device::Index(cpu_idx),
        precision: 0,
        max_batch,
        max_seq: 0,
        sessions: 1,
    };
    let s = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![config(NAME, 1), config("batch-a", 4), config("batch-b", 4)],
        MAX,
        Serve::default(),
    )
    .await
    .unwrap();
    s.load().await.unwrap();

    let mut c = Analysis::connect(format!("http://{}", s.local_addr())).await.unwrap().max_decoding_message_size(MAX);
    // Long batch linger holds admitted stream documents in the pending queue so we
    // can inspect the device queue gauge while each document is queued in flight.
    let mut graph_stream = open_stream(&mut c, 0, 4, 60_000).await;
    let graph_request = |id: &str, name: &str| AnalyzeStreamRequest {
        kind: Some(Kind::Document(AnalyzeDocument {
            id: id.into(),
            model: name.into(),
            text: b"Document graph runs on the CPU progressive pipeline.".to_vec(),
            output: AnalyzeOutput::DocumentGraph as i32,
            ..Default::default()
        })),
    };
    for id in ["dg-1", "dg-2"] {
        graph_stream.tx.send(graph_request(id, NAME)).await.unwrap();
        graph_stream.sent.push(id.into());
    }
    wait_for("both graphs queued", Duration::from_secs(5), || s.stream_stats().queued_items == 2).await;

    let during_graph = s.metrics();
    let zero_queue = format!("turbo_kserve_device_queue_depth{{device=\"{cpu_idx}\",backend=\"cpu\",kind=\"cpu\"}} 0");
    assert!(
        during_graph.lines().any(|l| l == "turbo_kserve_inflight_documents 2"),
        "inflight_documents must count both queued graph documents:\n{during_graph}"
    );
    assert!(
        during_graph.lines().any(|l| l == zero_queue),
        "DocumentGraph must not increment the model's device_queue_depth:\n{during_graph}"
    );
    let graph_answers = by_id(graph_stream.half_close()).await;
    assert!(matches!(graph_answers.get("dg-1"), Some(Outcome::DocumentGraph(_))));
    assert!(matches!(graph_answers.get("dg-2"), Some(Outcome::DocumentGraph(_))));
    assert_eq!(s.stream_stats().dispatched, 2, "each graph gets its own batch when max_batch=1");

    // A shared vocabulary and spare batch capacity still require one batch per model load.
    let before = s.stream_stats().dispatched;
    let mut mixed = open_stream(&mut c, 0, 4, 60_000).await;
    for name in ["batch-a", "batch-b"] {
        mixed.tx.send(graph_request(name, name)).await.unwrap();
        mixed.sent.push(name.into());
    }
    wait_for("both models queued", Duration::from_secs(5), || s.stream_stats().queued_items == 2).await;
    let answers = by_id(mixed.half_close()).await;
    for name in ["batch-a", "batch-b"] {
        assert!(matches!(answers.get(name), Some(Outcome::DocumentGraph(_))));
    }
    assert_eq!(s.stream_stats().dispatched - before, 2, "graph batches must respect load identity");

    // Conversely, a vector document on the same model DOES count on that device's queue gauge.
    let mut vec_stream = open_stream(&mut c, 0, 4, 60_000).await;
    vec_stream.send("vec-1", NAME, "Vector output executes on the model's session.", None).await;
    wait_for("vector doc queued", Duration::from_secs(5), || s.stream_stats().queued_items == 1).await;
    let during_vec = s.metrics();
    let one_queue = format!("turbo_kserve_device_queue_depth{{device=\"{cpu_idx}\",backend=\"cpu\",kind=\"cpu\"}} 1");
    assert!(
        during_vec.lines().any(|l| l == one_queue),
        "vector document must increment the model's device_queue_depth:\n{during_vec}"
    );
    let vec_answers = by_id(vec_stream.half_close()).await;
    assert!(matches!(vec_answers.get("vec-1"), Some(Outcome::Vectors(_))));

    s.stop().await;
}
