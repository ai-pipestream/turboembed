// The package fixtures are built once a process, at one path each: the
// server's other unit tests take them from here.
#[path = "../../tests/gliner_progressive/fixture.rs"]
pub(crate) mod gliner;
#[path = "../../tests/gliner2_progressive/fixture.rs"]
pub(crate) mod gliner2;
#[path = "../../tests/glirel_progressive/fixture.rs"]
pub(crate) mod glirel;

use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::config::{DEFAULT_MAX_MESSAGE_BYTES, Device, ModelConfig};
use crate::{Serve, Server};

#[tokio::test]
async fn gliner_package_scrape_tracks_activity_and_poisoning() {
    check_package("gliner", gliner::package_with_core()).await;
}

#[tokio::test]
async fn gliner2_package_scrape_tracks_activity_and_poisoning() {
    check_package("gliner2", gliner2::package_with_core()).await;
}

#[tokio::test]
async fn glirel_package_scrape_tracks_activity_and_poisoning() {
    check_package("glirel", glirel::package_with_core()).await;
}

async fn check_package(name: &str, bundle: PathBuf) {
    let runtime = crate::api::Runtime::create().unwrap();
    let cpu = (0..runtime.device_count().unwrap())
        .find(|&index| crate::api::field(&runtime.device_info(index).unwrap().backend) == "cpu")
        .unwrap();
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![ModelConfig {
            name: Some(name.into()),
            bundle: bundle.to_str().unwrap().into(),
            device: Device::Index(cpu),
            precision: turbo::TURBO_PRECISION_MODEL,
            max_batch: 0,
            max_seq: 0,
            sessions: 1,
        }],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve::default(),
    )
    .await
    .unwrap();
    server.load().await.unwrap();

    let models = server.state.listing();
    let model = &models[0];
    let with_run = |execute: &mut dyn FnMut()| match (model.gliner.get(), model.relations.get()) {
        (Some(gliner), None) => gliner.with_encoder_run_for_test(execute),
        (None, Some(gliner2)) => gliner2.with_encoder_run_for_test(execute),
        _ => panic!("expected one loaded package"),
    };
    let scrape = |active, idle, poisoned| {
        let rendered = server.metrics();
        for (metric, value) in
            [("active_sessions", active), ("idle_sessions", idle), ("poisoned_package_sessions", poisoned)]
        {
            let expected =
                format!("turbo_kserve_device_{metric}{{device=\"{cpu}\",backend=\"cpu\",kind=\"cpu\"}} {value}");
            assert!(rendered.lines().any(|line| line == expected), "{name}: missing {expected} in {rendered}");
        }
    };

    scrape(0, 1, 0);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| with_run(&mut || panic!("test run unwound"))))
            .is_err()
    );
    scrape(0, 1, 1);
    std::thread::scope(|scope| {
        let (entered, observe) = channel();
        let (release, released) = channel();
        let run = scope.spawn(move || {
            with_run(&mut || {
                entered.send(()).unwrap();
                // Release the guard on timeout even if the scrape waits for it.
                let _ = released.recv_timeout(Duration::from_secs(5));
            });
        });
        observe.recv_timeout(Duration::from_secs(5)).unwrap();
        scrape(1, 0, 1);
        release.send(()).unwrap();
        run.join().unwrap();
    });
    scrape(0, 1, 1);
    // Each run asked the package's lanes for its session and gave it
    // back, the one that unwound too (#3697).
    let rendered = server.metrics();
    for line in [
        format!(
            "turbo_kserve_model_session_requests_total{{model=\"{name}\",priority=\"interactive\",outcome=\"granted\"}} 2"
        ),
        format!("turbo_kserve_model_session_hold_seconds_count{{model=\"{name}\"}} 2"),
        format!("turbo_kserve_model_queue_depth{{model=\"{name}\",priority=\"interactive\"}} 0"),
    ] {
        assert!(rendered.lines().any(|l| l == line), "{name}: missing {line} in {rendered}");
    }
    server.stop().await;
}
