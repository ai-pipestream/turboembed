//! A GLiNER or GLiNER2 package's `sessions`, `max_batch` and `max_seq` in
//! the server (#2915): the package is loaded once with that many encoder
//! sessions, a call takes one of them, and the limits the sessions were
//! made with are the limits Capabilities reports. A step that finds every
//! session taken waits in its call's priority lane, inside its call's
//! deadline, and the wait is in the package's own series (#3697).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use tokio_stream::StreamExt as _;
use tonic::{Code, Request, Status};

use crate::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use crate::metrics::package_tests::{gliner, gliner2, glirel};
use crate::proto::ModelMetadataRequest;
use crate::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use crate::proto::result::analysis_service_client::AnalysisServiceClient;
use crate::proto::result::analyze_progressive_event::Event;
use crate::proto::result::*;
use crate::{Serve, Server};

struct Limits {
    sessions: u32,
    max_batch: u32,
    max_seq: u32,
}

/// The package served on the CPU through its core bundle, or why its load
/// was refused.
async fn serve(bundle: PathBuf, limits: Limits) -> Result<Server, String> {
    let runtime = crate::api::Runtime::create().unwrap();
    let cpu = (0..runtime.device_count().unwrap())
        .find(|&index| crate::api::field(&runtime.device_info(index).unwrap().backend) == "cpu")
        .unwrap();
    let model = ModelConfig {
        name: Some("package".into()),
        bundle: bundle.to_str().unwrap().into(),
        device: Device::Index(cpu),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: limits.max_batch,
        max_seq: limits.max_seq,
        sessions: limits.sessions,
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, Serve::default()).await.unwrap();
    match server.load().await {
        Ok(()) => Ok(server),
        Err(refusal) => {
            server.stop().await;
            Err(refusal)
        }
    }
}

async fn client(server: SocketAddr) -> AnalysisServiceClient<tonic::transport::Channel> {
    AnalysisServiceClient::connect(format!("http://{server}")).await.unwrap()
}

/// One `turbo:gliner` call over `text` on the model named `package`.
async fn gliner_step(server: SocketAddr, text: &str) -> bool {
    gliner_step_named(server, "package", text).await
}

/// One `turbo:gliner` call over `text` on `model`: whether the step completed.
async fn gliner_step_named(server: SocketAddr, model: &str, text: &str) -> bool {
    gliner_call(server, Request::new(gliner_request(model, text))).await.unwrap()
}

fn gliner_request(model: &str, text: &str) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "sessions".into(),
        text: text.into(),
        model: model.into(),
        steps: vec![
            "turbo-sentdetect:rules".into(),
            "turbo-tokenize:uax29-untyped".into(),
            "turbo:subwords".into(),
            "turbo:gliner".into(),
        ],
        open_span: Some(OpenSpanSchema {
            labels: vec!["person".into(), "location".into()],
            threshold: Some(0.0),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// One progressive call: whether it completed, or the status its stream
/// ended with. A failed step is a test failure.
async fn gliner_call(server: SocketAddr, request: Request<AnalyzePipelineRequest>) -> Result<bool, Status> {
    let mut stream = client(server).await.analyze_document_progressive(request).await?.into_inner();
    let mut completed = false;
    while let Some(event) = stream.next().await {
        match event?.event {
            Some(Event::StepFailed(failure)) => panic!("{failure:?}"),
            Some(Event::Complete(_)) => completed = true,
            _ => {}
        }
    }
    Ok(completed)
}

/// The value of the scrape's sample `series` (its name and labels), 0
/// when the scrape has no such sample yet.
fn sample(server: &Server, series: &str) -> f64 {
    let rendered = server.metrics();
    let line = rendered.lines().find_map(|line| line.strip_prefix(series)?.strip_prefix(' '));
    line.map_or(0.0, |value| value.parse().unwrap())
}

/// Returns once the scrape's sample `series` reads `value`.
async fn wait_for_sample(server: &Server, series: &str, value: f64) {
    let until = Instant::now() + Duration::from_secs(120);
    while sample(server, series) != value {
        assert!(Instant::now() < until, "{series} never read {value}:\n{}", server.metrics());
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn sessions_line(server: &Server, metric: &str) -> String {
    let rendered = server.metrics();
    let name = format!("turbo_kserve_device_{metric}{{");
    rendered.lines().find(|line| line.starts_with(&name)).unwrap_or_else(|| panic!("{metric} in {rendered}")).into()
}

/// While one of a package's sessions is held, a call is served by
/// another; with one session it waits for that one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_is_served_while_another_session_of_the_package_is_held() {
    for sessions in [1, 2] {
        let server = serve(gliner::package_with_core(), Limits { sessions, max_batch: 0, max_seq: 0 }).await.unwrap();
        assert!(sessions_line(&server, "idle_sessions").ends_with(&format!(" {sessions}")), "{sessions} idle");
        let model = server.state.listing().remove(0);
        let (entered, is_held) = channel();
        let (release, released) = channel::<()>();
        let holder = std::thread::spawn(move || {
            model.gliner.get().unwrap().with_encoder_run_for_test(|| {
                entered.send(()).unwrap();
                let _ = released.recv_timeout(Duration::from_secs(120));
            });
        });
        is_held.recv_timeout(Duration::from_secs(30)).unwrap();
        assert!(sessions_line(&server, "active_sessions").ends_with(" 1"), "one session is held");
        assert!(sessions_line(&server, "idle_sessions").ends_with(&format!(" {}", sessions - 1)));

        let call = gliner_step(server.local_addr(), "Ann met Bob in Paris.");
        tokio::pin!(call);
        // A call that has to wait is given half a second to show it.
        let patience = if sessions > 1 { Duration::from_secs(120) } else { Duration::from_millis(500) };
        let served_beside = tokio::time::timeout(patience, &mut call).await;
        assert_eq!(served_beside.ok(), (sessions > 1).then_some(true), "sessions={sessions}");
        release.send(()).unwrap();
        holder.join().unwrap();
        if sessions == 1 {
            assert!(call.await, "the call goes on once the one session is free");
        }
        server.stop().await;
    }
}

/// With every session of a package held, one more step waits for a
/// session in its call's lane, where the scrape counts it. A step whose
/// call has a deadline ends with DEADLINE_EXCEEDED when the deadline
/// passes, and takes no session. A step with no deadline is served once
/// a session is given back, and its wait is in the package's series.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_beyond_the_sessions_waits_in_its_lane_and_inside_its_deadline() {
    const TEXT: &str = "Ann met Bob in Paris.";
    let server = serve(gliner::package_with_core(), Limits { sessions: 1, max_batch: 0, max_seq: 0 }).await.unwrap();
    let of = |family: &str, labels: &str| format!("turbo_kserve_model_{family}{{model=\"package\"{labels}}}");
    let asks = |lane: &str, outcome: &str| {
        of("session_requests_total", &format!(",priority=\"{lane}\",outcome=\"{outcome}\""))
    };
    let depth = |lane: &str| of("queue_depth", &format!(",priority=\"{lane}\""));
    assert_eq!((sample(&server, &depth("interactive")), sample(&server, &depth("bulk"))), (0.0, 0.0));

    let model = server.state.listing().remove(0);
    let (entered, is_held) = channel();
    let (release, released) = channel::<()>();
    let holder = std::thread::spawn(move || {
        model.gliner.get().unwrap().with_encoder_run_for_test(|| {
            entered.send(()).unwrap();
            let _ = released.recv_timeout(Duration::from_secs(300));
        });
    });
    is_held.recv_timeout(Duration::from_secs(30)).unwrap();
    assert_eq!(sample(&server, &asks("interactive", "granted")), 1.0, "the held session was asked for in the lanes");

    // A deadline that passes while the step waits ends the call.
    let mut request = Request::new(gliner_request("package", TEXT));
    request.set_timeout(Duration::from_secs(2));
    let call = tokio::spawn(gliner_call(server.local_addr(), request));
    wait_for_sample(&server, &depth("interactive"), 1.0).await;
    let ended = tokio::time::timeout(Duration::from_secs(60), call).await.expect("the deadline ends the wait");
    assert_eq!(ended.unwrap().unwrap_err().code(), Code::DeadlineExceeded);
    wait_for_sample(&server, &depth("interactive"), 0.0).await;
    assert_eq!(sample(&server, &asks("interactive", "cancelled")), 1.0);
    assert_eq!(sample(&server, &asks("interactive", "granted")), 1.0, "the expired step took no session");
    assert!(sessions_line(&server, "active_sessions").ends_with(" 1"), "the one session is still its holder's");

    // A step with no deadline waits in the lane its call names.
    let mut request = Request::new(gliner_request("package", TEXT));
    request.metadata_mut().insert("x-turbo-priority", "bulk".parse().unwrap());
    let call = tokio::spawn(gliner_call(server.local_addr(), request));
    wait_for_sample(&server, &depth("bulk"), 1.0).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!call.is_finished(), "the step waits while the session is held");
    assert_eq!(sample(&server, &asks("bulk", "granted")), 0.0);
    release.send(()).unwrap();
    holder.join().unwrap();
    assert!(call.await.unwrap().unwrap(), "the step is served once the session is given back");

    assert_eq!((sample(&server, &depth("interactive")), sample(&server, &depth("bulk"))), (0.0, 0.0));
    assert_eq!(sample(&server, &asks("bulk", "granted")), 1.0);
    assert_eq!(sample(&server, &asks("bulk", "cancelled")), 0.0);
    assert_eq!(sample(&server, &of("queue_wait_seconds_count", ",priority=\"bulk\"")), 1.0);
    let waited = sample(&server, &of("queue_wait_seconds_sum", ",priority=\"bulk\""));
    assert!(waited >= 0.3, "the step's wait for the held session is counted: {waited}");
    assert_eq!(sample(&server, &of("session_hold_seconds_count", "")), 2.0, "the holder's run and the step's");
    server.stop().await;
}

/// The package's rows a run and tokens a row, as Capabilities lists them
/// and as ModelMetadata's `session_info` does: the two agree.
async fn limits_reported(server: &Server) -> (u32, u32) {
    let listed = client(server.local_addr()).await.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let [bundle] = &listed.bundles[..] else { panic!("one package: {listed:?}") };
    let mut kserve = GrpcInferenceServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let request = ModelMetadataRequest { name: "package".into(), version: String::new() };
    let metadata = kserve.model_metadata(request).await.unwrap().into_inner();
    let session = |key: &str| metadata.properties[&format!("session_info.{key}")].parse::<u32>().unwrap();
    assert_eq!((session("max_batch"), session("max_seq")), (bundle.batch_limit, bundle.context_limit));
    (bundle.batch_limit, bundle.context_limit)
}

/// The fixture's core bundle takes 8 rows of 32 tokens. Limits within
/// those are the sessions' and are reported; limits over them refuse the
/// load, and name the limit.
#[tokio::test]
async fn max_batch_and_max_seq_are_the_sessions_limits_or_refuse_the_load() {
    let serve_gliner =
        |max_batch, max_seq| serve(gliner::package_with_core(), Limits { sessions: 1, max_batch, max_seq });
    for ((max_batch, max_seq), reported) in [((0, 0), (1, 32)), ((4, 0), (4, 32)), ((8, 16), (8, 16))] {
        let server = serve_gliner(max_batch, max_seq).await.unwrap();
        assert_eq!(limits_reported(&server).await, reported, "max_batch={max_batch},max_seq={max_seq}");
        assert!(
            gliner_step(server.local_addr(), "Ann met Bob. Bob met Ann. Ann left. Bob stayed. Ann came back.").await
        );
        server.stop().await;
    }
    for ((max_batch, max_seq), says) in
        [((9, 0), "max_batch 9 is over the model's 8"), ((0, 33), "max_seq 33 is over the model's 32")]
    {
        let refusal = serve_gliner(max_batch, max_seq).await.err().expect("a limit over the bundle's");
        assert!(refusal.contains(says), "{refusal}");
    }

    // A relation call is one row: a GLiNER2 package takes sessions and a
    // sequence limit, and refuses a batch it would never form.
    let serve_gliner2 = |limits| serve(gliner2::package_with_core(), limits);
    let server = serve_gliner2(Limits { sessions: 3, max_batch: 1, max_seq: 0 }).await.unwrap();
    assert!(sessions_line(&server, "idle_sessions").ends_with(" 3"), "three relation sessions");
    assert_eq!(limits_reported(&server).await.0, 1);
    server.stop().await;
    let refusal = serve_gliner2(Limits { sessions: 1, max_batch: 2, max_seq: 0 }).await.err().expect("two rows");
    assert!(refusal.contains("max_batch 2: a GLiNER2 relation call is one row"), "{refusal}");

    let server = serve_gliner2(Limits { sessions: 2, max_batch: 0, max_seq: 16 }).await.unwrap();
    assert_eq!(limits_reported(&server).await, (1, 16), "a lower max_seq is the relation session");
    assert!(sessions_line(&server, "idle_sessions").ends_with(" 2"));
    server.stop().await;
    let refusal =
        serve_gliner2(Limits { sessions: 1, max_batch: 0, max_seq: 129 }).await.err().expect("over the bundle");
    assert!(refusal.contains("max_seq 129 is over the model's"), "{refusal}");

    // GLiREL relation packages pool sibling encoder sessions and enforce the
    // same single-row relation batch contract.
    let serve_glirel = |limits| serve(glirel::package_with_core(), limits);
    let server = serve_glirel(Limits { sessions: 3, max_batch: 1, max_seq: 0 }).await.unwrap();
    assert!(sessions_line(&server, "idle_sessions").ends_with(" 3"), "three GLiREL sessions");
    assert_eq!(limits_reported(&server).await, (1, 128));
    server.stop().await;
    let refusal = serve_glirel(Limits { sessions: 1, max_batch: 2, max_seq: 0 }).await.err().expect("two rows");
    assert!(refusal.contains("max_batch 2: a GLiREL relation call is one row"), "{refusal}");

    let server = serve_glirel(Limits { sessions: 2, max_batch: 0, max_seq: 16 }).await.unwrap();
    assert_eq!(limits_reported(&server).await, (1, 16));
    assert!(sessions_line(&server, "idle_sessions").ends_with(" 2"));
    server.stop().await;
    let refusal =
        serve_glirel(Limits { sessions: 1, max_batch: 0, max_seq: 129 }).await.err().expect("over the bundle");
    assert!(refusal.contains("max_seq 129 is over the model's"), "{refusal}");
}

/// A package with no core bundle stays on the CPU encoder: `sessions`,
/// `max_batch` and `max_seq` do not open sessions or change its limits.
#[tokio::test]
async fn a_package_without_a_core_bundle_keeps_its_own_limits() {
    let server = serve(gliner::package(), Limits { sessions: 4, max_batch: 8, max_seq: 8 }).await.unwrap();
    assert_eq!(limits_reported(&server).await, (1, 32));
    assert!(sessions_line(&server, "idle_sessions").ends_with(" 0"), "{}", server.metrics());
    assert!(gliner_step(server.local_addr(), "Ann met Bob in Paris.").await);
    server.stop().await;
}

/// Two packages on one device add their sessions. Neither count is the
/// other's, and neither is one.
#[tokio::test]
async fn two_packages_on_one_device_add_their_sessions() {
    let runtime = crate::api::Runtime::create().unwrap();
    let cpu = (0..runtime.device_count().unwrap())
        .find(|&index| crate::api::field(&runtime.device_info(index).unwrap().backend) == "cpu")
        .unwrap();
    let model = |name: &str, bundle: std::path::PathBuf, sessions: u32| ModelConfig {
        name: Some(name.into()),
        bundle: bundle.to_str().unwrap().into(),
        device: Device::Index(cpu),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions,
    };
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model("gliner", gliner::package_with_core(), 2), model("gliner2", gliner2::package_with_core(), 3)],
        MAX,
        Serve::default(),
    )
    .await
    .unwrap();
    server.load().await.expect("both packages load");
    assert!(sessions_line(&server, "idle_sessions").ends_with(" 5"), "{}", server.metrics());
    assert!(gliner_step_named(server.local_addr(), "gliner", "Ann met Bob in Paris.").await);
    server.stop().await;
}
