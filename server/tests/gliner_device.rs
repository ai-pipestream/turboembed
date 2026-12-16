//! Device selection for unsealed GLiNER and GLiNER2 packages.
//! Explicit CPU and automatic selection load the fixtures on CPU.
//! Explicit accelerator requests fail without registering a serving model.
//! Index and precision checks cover invalid choices and shifted device indices.

#![cfg(feature = "full")]

mod common;
#[path = "gliner_progressive/fixture.rs"]
mod gliner;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2;

use std::path::PathBuf;

use common::{cpu_name, load_req, refusal, serve};
use tonic::Code;
use turbo_kserve::api::{Runtime, TURBO_E_DEVICE_NOT_FOUND, TURBO_E_UNSUPPORTED_OPTION, field, version};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::device::Named;
use turbo_kserve::proto::health::HealthCheckRequest;
use turbo_kserve::proto::health::health_check_response::ServingStatus;
use turbo_kserve::proto::health::health_client::HealthClient;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{CapabilitiesRequest, DeviceBackend, DeviceName};
use turbo_kserve::{Serve, Server};

/// Whether the runtime lists `named`: a listed accelerator is refused as
/// not the CPU, one not listed as not found.
fn lists(named: Named) -> bool {
    let rt = Runtime::create().unwrap();
    (0..rt.device_count().unwrap()).any(|i| {
        let d = rt.device_info(i).unwrap();
        field(&d.backend) == named.backend && d.ordinal == named.ordinal
    })
}

/// The runtime index of the CPU device on this host.
fn cpu_index() -> u32 {
    let rt = Runtime::create().unwrap();
    (0..64)
        .find(|&i| rt.device_info(i).is_ok_and(|d| d.kind == turbo::TURBO_DEVICE_CPU))
        .expect("the runtime lists a CPU")
}

/// Whether a linked backend ahead of the CPU lists no device, so the
/// CPU's index has moved and is refused as a typed index (#2508).
fn cpu_index_moved() -> bool {
    let rt = Runtime::create().unwrap();
    let backends: Vec<String> =
        (0..rt.device_count().unwrap()).map(|i| field(&rt.device_info(i).unwrap().backend)).collect();
    version().split_whitespace().skip(1).take_while(|b| *b != "cpu").any(|b| !backends.iter().any(|l| l == b))
}

async fn startup_refuses(name: &str, path: PathBuf, device: Named, expected: &str) {
    let model = ModelConfig {
        name: Some(name.into()),
        bundle: path.to_str().unwrap().into(),
        device: Device::Named(device),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, Serve::default()).await.unwrap();
    let result = server.load().await;
    let mut health = HealthClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let status = health.check(HealthCheckRequest { service: name.into() }).await.unwrap().into_inner().status();
    server.stop().await;
    assert_eq!(status, ServingStatus::NotServing, "{name} reported ready: {result:?}");
    let error = result.unwrap_err();
    let code = if lists(device) { "TURBO_E_UNSUPPORTED_OPTION" } else { "TURBO_E_DEVICE_NOT_FOUND" };
    assert!(error.contains(expected) && error.contains(code), "{error}");
}

#[tokio::test]
async fn startup_refuses_named_npu_for_gliner() {
    startup_refuses("gliner", gliner::package(), Named::parse("npu:0").unwrap(), "npu:0").await;
}

#[tokio::test]
async fn startup_refuses_named_npu_for_gliner2() {
    startup_refuses("gliner2", gliner2::package(), Named::parse("npu:0").unwrap(), "npu:0").await;
}

#[tokio::test]
async fn startup_refuses_invalid_cpu_ordinal() {
    // Unlike CLI parsing, the Rust startup API accepts a constructed Named.
    startup_refuses("gliner", gliner::package(), Named { backend: "cpu", ordinal: 7 }, "cpu:7").await;
}

async fn load_bundle_cpu_modes(name: &str, path: PathBuf) {
    let (server, mut client) = serve().await;
    let mut health = HealthClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let mut req = load_req(name, path.to_str().unwrap(), 1, 0);
    req.device_name = Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: 0 });
    let result = client.load_bundle(req.clone()).await;
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert!(caps.bundles.iter().all(|b| b.name != name), "{name} registered: {result:?}");
    let error = result.unwrap_err();
    let expected = if lists(Named { backend: "cuda", ordinal: 0 }) {
        (Code::Unimplemented, TURBO_E_UNSUPPORTED_OPTION)
    } else {
        (Code::FailedPrecondition, TURBO_E_DEVICE_NOT_FOUND)
    };
    assert_eq!(refusal(&error), expected, "{error:?}");
    assert!(error.message().contains("cuda:0"), "{error:?}");
    let status = health.check(HealthCheckRequest { service: name.into() }).await.unwrap_err();
    assert_eq!(status.code(), Code::NotFound);

    for (mode, device, select) in [("cpu", cpu_name(), false), ("auto", None, true)] {
        req.name = format!("{name}-{mode}");
        req.device_name = device;
        req.select_device = select;
        client.load_bundle(req.clone()).await.unwrap();
        let status =
            health.check(HealthCheckRequest { service: req.name.clone() }).await.unwrap().into_inner().status();
        assert_eq!(status, ServingStatus::Serving, "{name} with {mode}");
    }
    server.stop().await;
}

#[tokio::test]
async fn load_bundle_refuses_named_cuda_but_keeps_gliner_cpu_modes() {
    load_bundle_cpu_modes("gliner", gliner::package()).await;
}

#[tokio::test]
async fn load_bundle_refuses_named_cuda_but_keeps_gliner2_cpu_modes() {
    load_bundle_cpu_modes("gliner2", gliner2::package()).await;
}

/// A GLiNER load by runtime index and precision, with no device name.
async fn load(device: u32, precision: u32) -> Result<(), tonic::Status> {
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let mut req = load_req("gliner", gliner::package().to_str().unwrap(), 1, precision);
    req.device = device;
    req.device_name = None;
    let result = client.load_bundle(req).await.map(|_| ());
    server.stop().await;
    result
}

#[tokio::test]
async fn a_device_the_runtime_does_not_list_is_refused() {
    let e = load(9999, 0).await.unwrap_err();
    assert!(e.message().contains("9999"), "{e:?}");
}

#[tokio::test]
async fn a_precision_the_cpu_encoder_does_not_run_at_is_refused() {
    // PRECISION_FASTEST; refused whatever device was named, before any load.
    let e = load(9999, 1).await.unwrap_err();
    assert!(e.message().contains("PRECISION_FASTEST"), "{e:?}");
}

#[tokio::test]
async fn the_cpu_by_its_own_index_loads_unless_its_number_moved() {
    for precision in [0, 2] {
        // PRECISION_EXACT (2) is the f32 the CPU encoder computes in.
        let result = load(cpu_index(), precision).await;
        if cpu_index_moved() {
            let e = result.unwrap_err();
            assert_eq!(refusal(&e), (Code::FailedPrecondition, TURBO_E_DEVICE_NOT_FOUND), "{e:?}");
            assert!(e.message().contains("numbers have moved"), "{e:?}");
        } else {
            result.unwrap();
        }
    }
}

#[tokio::test]
async fn a_listed_device_that_is_not_the_cpu_is_refused() {
    let rt = Runtime::create().unwrap();
    let Some(index) = (0..64).find(|&i| rt.device_info(i).is_ok_and(|d| d.kind != turbo::TURBO_DEVICE_CPU)) else {
        eprintln!("skipped: the runtime lists no non-cpu device");
        return;
    };
    let e = load(index, 0).await.unwrap_err();
    // Refused either way: missing embedded artifact for non-cpu backend, or numbers moved.
    let m = e.message();
    assert!(m.contains("no encoder-bundle artifact") || m.contains("numbers have moved"), "{e:?}");
}
