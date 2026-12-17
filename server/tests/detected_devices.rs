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

    // Each device as the runtime describes it, in the runtime's order. A
    // device whose description cannot be read is listed by backend and
    // ordinal alone, so only its text fields are compared then.
    let rt = Runtime::create().unwrap();
    assert_eq!(caps.devices.len(), rt.device_count().unwrap() as usize);
    for (i, d) in caps.devices.iter().enumerate() {
        let answered = (d.device_name.clone(), d.arch.clone(), d.vendor.clone());
        match rt.device_info(i as u32) {
            Ok(info) => {
                assert_eq!((name(d.backend).to_owned(), d.ordinal), (field(&info.backend), info.ordinal));
                assert_eq!(answered, (field(&info.name), field(&info.arch), field(&info.vendor)));
            }
            Err(_) => assert_eq!(answered, Default::default(), "{d:?}"),
        }
    }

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
        // What the runtime recorded for the backend, with devices or without.
        if b.linked {
            assert_eq!(b.probe_failure, rt.probe_failure(name(b.backend)).unwrap().unwrap_or_default(), "{b:?}");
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

/// Creating a runtime probes every linked backend. However many first
/// calls arrive together, the server creates one: the binary's stderr
/// has each backend's device count once.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_calls_that_arrive_together_create_one_runtime() {
    use std::io::{BufRead, BufReader, Read};
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_turbo-kserve"))
        .args(["--listen", "127.0.0.1:0", "--admin"])
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = BufReader::new(child.stderr.take().unwrap());
    let (mut said, mut at) = (String::new(), None);
    while !said.ends_with("turbo-kserve: ready\n") {
        let from = said.len();
        assert!(err.read_line(&mut said).unwrap() > 0, "the server exited before ready: {said}");
        at = said[from..].trim().strip_prefix("turbo-kserve: listening on ").map(str::to_owned).or(at);
    }
    assert!(!said.contains("backend lists"), "nothing is loaded, so no runtime yet: {said}");
    // Each caller on a connection of its own, all let go at once.
    let (at, go) =
        (format!("http://{}", at.expect("the listening line")), std::sync::Arc::new(tokio::sync::Barrier::new(64)));
    let mut calls = Vec::new();
    for _ in 0..64 {
        let (mut c, go) = (AnalysisServiceClient::connect(at.clone()).await.unwrap(), go.clone());
        calls.push(tokio::spawn(async move {
            go.wait().await;
            c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner()
        }));
    }
    let mut answers = Vec::new();
    for call in calls {
        answers.push(call.await.unwrap());
    }
    assert!(
        answers.iter().all(|a| !a.devices.is_empty() && a.devices == answers[0].devices),
        "every caller is answered"
    );
    child.kill().unwrap();
    child.wait().unwrap();
    err.read_to_string(&mut said).unwrap();
    let listed = said.lines().filter(|l| l.contains("the cpu backend lists")).count();
    assert_eq!(listed, 1, "one runtime, so one listing of the CPU backend:\n{said}");
}
