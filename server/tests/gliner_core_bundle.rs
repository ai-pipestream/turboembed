//! Server tests for GLiNER and GLiNER2 packages carrying their sealed
//! `encoder-bundle/` (`#2914`): single `bundle=` path loading on CPU and GPU,
//! 1-tensor weight tamper refusal, and `TURBO_E_UNSUPPORTED_OPTION` when a
//! package lacks an artifact for the requested backend.

#![cfg(feature = "full")]

mod common;
#[path = "gliner_progressive/fixture.rs"]
mod gliner;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2;

use std::fs;
use std::path::Path;

use common::{cpu_name, load_req, refusal, serve};
use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo::deberta::package::CORE_BUNDLE_SUBDIR;
use turbo_kserve::api::{Runtime, TURBO_E_BUNDLE_INVALID, TURBO_E_UNSUPPORTED_OPTION, field, version};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::ModelMetadataRequest;
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, DeviceBackend, DeviceName, Dtype, OpenSpanSchema, Precision,
};
use turbo_kserve::{Serve, Server};
use turbo_scratch::Scratch;

fn copy_dir_all(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir_all(&from, &to);
        } else {
            fs::copy(&from, &to).unwrap();
        }
    }
}

fn device_available(backend: &str) -> Option<(u32, u32)> {
    let rt = Runtime::create().unwrap();
    (0..rt.device_count().unwrap()).find_map(|i| {
        let d = rt.device_info(i).unwrap();
        (field(&d.backend) == backend).then_some((i, d.ordinal))
    })
}

fn proto_backend(name: &str) -> DeviceBackend {
    match name {
        "cpu" => DeviceBackend::Cpu,
        "cuda" => DeviceBackend::Cuda,
        "levelzero" => DeviceBackend::Levelzero,
        "metal" => DeviceBackend::Metal,
        other => panic!("unexpected backend {other}"),
    }
}

#[tokio::test]
async fn single_bundle_path_serves_gliner_and_gliner2_on_cpu_and_available_gpus() {
    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    let req_l0 = std::env::var("TURBO_TEST_REQUIRE_LEVELZERO").is_ok_and(|v| !v.is_empty() && v != "0");
    let linked = version();
    let mut targets: Vec<(&str, DeviceBackend, u32)> = vec![("cpu", DeviceBackend::Cpu, 0)];
    for backend in ["cuda", "levelzero", "metal"] {
        if let Some((_, ord)) = device_available(backend) {
            targets.push((backend, proto_backend(backend), ord));
        } else if (backend == "cuda" && req_cuda) || (backend == "levelzero" && req_l0) {
            panic!("TURBO_TEST_REQUIRE_{} set but no device listed ({linked})", backend.to_uppercase());
        }
    }

    for (backend_name, pb, ord) in targets {
        let (server, mut client) = serve().await;
        for (name, pkg_path) in
            [("gliner-pkg", gliner::package_with_core()), ("gliner2-pkg", gliner2::package_with_core())]
        {
            let mut req = load_req(name, pkg_path.to_str().unwrap(), 1, 0);
            req.device_name = Some(DeviceName { backend: pb as i32, ordinal: ord });
            let resp = client.load_bundle(req).await.unwrap().into_inner();
            let exec = resp.capabilities.unwrap().execution.unwrap();
            assert_eq!(exec.backend, pb as i32, "{name} on {backend_name}");
        }
        // Run progressive inference on the loaded GLiNER package.
        let mut stream = client
            .analyze_document_progressive(AnalyzePipelineRequest {
                doc_id: format!("doc-{backend_name}"),
                text: "Alice visited Paris.".into(),
                model: "gliner-pkg".into(),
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
                    token_windows: false,
                    verify_english_mentions: false,
                    prompts: Vec::new(),
                    ensemble: None,
                }),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let mut done = false;
        while let Some(ev) = stream.next().await {
            if let Some(Event::Complete(_)) = ev.unwrap().event {
                done = true;
            }
        }
        assert!(done, "progressive inference did not complete on {backend_name}");
        server.stop().await;
    }
}

#[tokio::test]
async fn server_refuses_one_tensor_tamper_in_embedded_core_bundle() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-tamper-{}", std::process::id())));
    for (name, src) in [("gliner", gliner::package_with_core()), ("gliner2", gliner2::package_with_core())] {
        let pkg = dir.join(name);
        copy_dir_all(&src, &pkg);
        let core_dir = pkg.join(CORE_BUNDLE_SUBDIR);
        let weights_path = core_dir.join("weights/model.safetensors");
        let raw = fs::read(&weights_path).unwrap();
        let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
        let off = hdr["encoder.layer.0.output.dense.bias"]["data_offsets"][0].as_u64().unwrap() as usize + 8 + n;
        let mut tampered = raw;
        tampered[off + 3] ^= 0x01;
        fs::write(&weights_path, tampered).unwrap();
        let mut core_m: serde_json::Value =
            serde_json::from_slice(&fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
        core_m.as_object_mut().unwrap().remove("files");
        turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
        turbo::deberta::package::write_package_seal(&pkg).unwrap();

        let (server, mut client) = serve().await;
        let mut req = load_req(name, pkg.to_str().unwrap(), 1, 0);
        req.device_name = cpu_name();
        let err = client.load_bundle(req).await.unwrap_err();
        assert_eq!(refusal(&err), (Code::FailedPrecondition, TURBO_E_BUNDLE_INVALID), "{err:?}");
        assert!(err.message().contains("encoder.layer.0.output.dense.bias"), "{err:?}");
        server.stop().await;
    }
}

#[tokio::test]
async fn server_refuses_missing_backend_artifact_with_unsupported_option_naming_backend() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-no-art-{}", std::process::id())));
    for (name, src) in [("gliner", gliner::package_with_core()), ("gliner2", gliner2::package_with_core())] {
        let pkg = dir.join(name);
        copy_dir_all(&src, &pkg);
        let core_dir = pkg.join(CORE_BUNDLE_SUBDIR);
        let mut core_m: serde_json::Value =
            serde_json::from_slice(&fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
        core_m["artifacts"][0]["backends"] = serde_json::json!(["cuda"]);
        core_m.as_object_mut().unwrap().remove("files");
        turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
        turbo::deberta::package::write_package_seal(&pkg).unwrap();

        let (server, mut client) = serve().await;
        let mut req = load_req(name, pkg.to_str().unwrap(), 1, 0);
        req.device_name = cpu_name();
        let rpc_err = client.load_bundle(req).await.unwrap_err();
        assert_eq!(refusal(&rpc_err).1, TURBO_E_UNSUPPORTED_OPTION, "{rpc_err:?}");
        assert!(rpc_err.message().contains("cpu"), "{rpc_err:?}");
        server.stop().await;

        let model = ModelConfig {
            name: Some(name.into()),
            bundle: pkg.to_str().unwrap().into(),
            device: Device::Named(turbo_kserve::device::Named { backend: "cpu", ordinal: 0 }),
            precision: 0,
            max_batch: 0,
            max_seq: 0,
            sessions: 1,
        };
        let server = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, Serve::default()).await.unwrap();
        let err = server.load().await.unwrap_err();
        server.stop().await;
        assert!(err.contains("TURBO_E_UNSUPPORTED_OPTION"), "{err}");
        assert!(err.contains("cpu"), "{err}");
    }
}

#[tokio::test]
async fn sealed_packages_serve_at_fastest_in_f16_on_cuda_and_refuse_fastest_on_cpu() {
    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    let (server, mut client) = serve().await;
    let mut kserve = GrpcInferenceServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();

    // CPU always refuses PRECISION_FASTEST on sealed GLiNER and GLiNER2 packages.
    for (name, pkg_path) in [("gliner-cpu", gliner::package_with_core()), ("gliner2-cpu", gliner2::package_with_core())]
    {
        let mut req = load_req(name, pkg_path.to_str().unwrap(), 1, turbo::TURBO_PRECISION_FASTEST);
        req.device_name = cpu_name();
        let err = client.load_bundle(req).await.unwrap_err();
        assert_eq!(refusal(&err), (Code::Unimplemented, TURBO_E_UNSUPPORTED_OPTION), "{err:?}");
        assert!(err.message().contains("PRECISION_FASTEST"), "{err:?}");
        assert!(err.message().contains("(cpu): precision PRECISION_FASTEST"), "{err:?}");
        assert!(err.message().contains("cpu has no F16 DeBERTa-v2 encoder"), "{err:?}");
    }

    // Level Zero refuses PRECISION_FASTEST until a real B70 parity and
    // per-shape timing receipt exists (#2921); the refusal names the backend.
    let req_levelzero = std::env::var("TURBO_TEST_REQUIRE_LEVELZERO").is_ok_and(|v| !v.is_empty() && v != "0");
    if let Some((_, ord)) = device_available("levelzero") {
        for (name, pkg_path) in
            [("gliner-lz", gliner::package_with_core()), ("gliner2-lz", gliner2::package_with_core())]
        {
            let mut req = load_req(name, pkg_path.to_str().unwrap(), 1, turbo::TURBO_PRECISION_FASTEST);
            req.device_name = Some(DeviceName { backend: DeviceBackend::Levelzero as i32, ordinal: ord });
            let err = client.load_bundle(req).await.unwrap_err();
            assert_eq!(refusal(&err), (Code::Unimplemented, TURBO_E_UNSUPPORTED_OPTION), "{err:?}");
            assert!(err.message().contains("PRECISION_FASTEST"), "{err:?}");
            assert!(err.message().contains("on cuda alone"), "{err:?}");
            assert!(err.message().contains("levelzero has no F16 DeBERTa-v2 encoder enabled"), "{err:?}");
        }
    } else if req_levelzero {
        panic!("TURBO_TEST_REQUIRE_LEVELZERO set but no levelzero device listed ({})", version());
    }

    if let Some((_, ord)) = device_available("cuda") {
        for (name, pkg_path) in
            [("gliner-f16", gliner::package_with_core()), ("gliner2-f16", gliner2::package_with_core())]
        {
            let mut req = load_req(name, pkg_path.to_str().unwrap(), 1, turbo::TURBO_PRECISION_FASTEST);
            req.device_name = Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: ord });
            let resp = client.load_bundle(req).await.unwrap().into_inner();
            let exec = resp.capabilities.unwrap().execution.unwrap();
            assert_eq!(exec.backend, DeviceBackend::Cuda as i32, "{name}");
            assert_eq!(exec.precision, Precision::Fastest as i32, "{name}");
            assert_eq!(exec.compute_dtype, Dtype::F16 as i32, "{name}");

            let meta = kserve
                .model_metadata(ModelMetadataRequest { name: name.into(), version: String::new() })
                .await
                .unwrap()
                .into_inner();
            assert_eq!(meta.properties.get("session_info.precision").map(String::as_str), Some("PRECISION_FASTEST"));
            assert_eq!(meta.properties.get("session_info.compute_dtype").map(String::as_str), Some("DTYPE_F16"));
            assert_eq!(meta.properties.get("execution.precision").map(String::as_str), Some("PRECISION_FASTEST"));
            assert_eq!(meta.properties.get("execution.compute_dtype").map(String::as_str), Some("DTYPE_F16"));
        }

        let mut stream = client
            .analyze_document_progressive(AnalyzePipelineRequest {
                doc_id: "doc-cuda-fastest".into(),
                text: "Alice visited Paris.".into(),
                model: "gliner-f16".into(),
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
                    token_windows: false,
                    prompts: Vec::new(),
                    ensemble: None,
                }),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let mut done = false;
        while let Some(ev) = stream.next().await {
            if let Some(Event::Complete(_)) = ev.unwrap().event {
                done = true;
            }
        }
        assert!(done, "progressive inference did not complete on cuda FASTEST");
    } else if req_cuda {
        panic!("TURBO_TEST_REQUIRE_CUDA set but no cuda device listed ({})", version());
    }

    server.stop().await;
}
