//! Capabilities lists the devices of the machine and the backends of the
//! build (docs/grpc-analysis.md, Devices found), in both builds, before
//! anything is loaded: a client offers a device from this list.
//!
//! The tests hold on any host. They compare the answer with what the
//! runtime itself lists here, so a host with a GPU checks the GPU rows
//! and a host without checks the CPU row and the empty backends.

#[path = "kserve/mod.rs"]
mod kserve;

use kserve::*;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{CapabilitiesRequest, CapabilitiesResponse, DeviceBackend, DeviceKind};

async fn capabilities(s: &Server) -> CapabilitiesResponse {
    let mut c = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner()
}

/// The backend names of `turbo_version()`, in device order.
fn linked() -> Vec<String> {
    version().split_whitespace().skip(1).map(str::to_owned).collect()
}

fn name(backend: i32) -> &'static str {
    match DeviceBackend::try_from(backend).unwrap() {
        DeviceBackend::Cpu => "cpu",
        DeviceBackend::Cuda => "cuda",
        DeviceBackend::Levelzero => "levelzero",
        DeviceBackend::Metal => "metal",
        DeviceBackend::Hailo => "hailo",
        DeviceBackend::Npu => "npu",
        DeviceBackend::Unspecified => panic!("a device or backend with no backend"),
    }
}

#[tokio::test]
async fn a_server_with_nothing_loaded_lists_what_the_runtime_lists() {
    let serve = Serve { admin: true, ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, serve).await.unwrap();
    let caps = capabilities(&s).await;
    assert!(caps.bundles.is_empty(), "nothing is loaded");

    // Each device as the runtime describes it, in the runtime's order.
    let rt = Runtime::create().unwrap();
    let mut direct = Vec::new();
    for i in 0..rt.device_count().unwrap() {
        let d = rt.device_info(i).unwrap();
        direct.push((field(&d.backend), d.ordinal, field(&d.name), field(&d.arch), field(&d.vendor)));
    }
    let answered: Vec<_> = caps
        .devices
        .iter()
        .map(|d| (name(d.backend).to_owned(), d.ordinal, d.device_name.clone(), d.arch.clone(), d.vendor.clone()))
        .collect();
    assert_eq!(answered, direct);

    // The CPU is always there, last, and described.
    let cpu = caps.devices.last().expect("the CPU");
    assert_eq!((cpu.backend, cpu.ordinal, cpu.kind), (DeviceBackend::Cpu as i32, 0, DeviceKind::Cpu as i32));
    assert!(!cpu.device_name.is_empty() && !cpu.arch.is_empty() && cpu.memory_total > 0, "{cpu:?}");

    // Every backend once: the linked ones first, in device order.
    let mut all: Vec<&str> = caps.backends.iter().map(|b| name(b.backend)).collect();
    let listed_linked: Vec<&str> = caps.backends.iter().filter(|b| b.linked).map(|b| name(b.backend)).collect();
    assert_eq!(listed_linked, linked());
    assert_eq!(&all[..listed_linked.len()], &listed_linked[..]);
    all.sort_unstable();
    assert_eq!(all, ["cpu", "cuda", "hailo", "levelzero", "metal", "npu"]);
    for b in &caps.backends {
        let count = caps.devices.iter().filter(|d| d.backend == b.backend).count() as u32;
        assert_eq!(b.devices, count, "{b:?}");
        if !b.linked {
            assert_eq!((b.devices, b.probe_failure.as_str()), (0, ""), "{b:?}");
        }
        if b.devices > 0 {
            assert_eq!(b.probe_failure, "", "{b:?}");
        }
    }

    // The listing is read once: a second answer is the same.
    let again = capabilities(&s).await;
    assert_eq!((again.devices, again.backends), (caps.devices, caps.backends));
    s.stop().await;
}

#[tokio::test]
async fn a_loaded_bundle_runs_on_one_of_the_listed_devices() {
    let (s, _) = serve(1).await;
    let caps = capabilities(&s).await;
    let execution = caps.bundles[0].execution.clone().expect("where the bundle runs");
    let on = caps.devices.iter().find(|d| d.backend == execution.backend && d.ordinal == execution.ordinal);
    let on = on.unwrap_or_else(|| panic!("{execution:?} is not among {:?}", caps.devices));
    assert_eq!((on.kind, on.device_name.as_str()), (execution.kind, execution.device_name.as_str()));
    s.stop().await;
}
