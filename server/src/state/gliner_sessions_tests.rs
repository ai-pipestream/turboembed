//! A GLiNER or GLiNER2 package's `sessions`, `max_batch` and `max_seq` in
//! the server (#2915): the package is loaded once with that many encoder
//! sessions, a call takes one of them, and the limits the sessions were
//! made with are the limits Capabilities reports.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::time::Duration;

use tokio_stream::StreamExt as _;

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
    let request = AnalyzePipelineRequest {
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
            nested: false,
            prompts: Vec::new(),
            token_windows: false,
            verify_english_mentions: false,
            ensemble: None,
        }),
        ..Default::default()
    };
    let mut stream = client(server).await.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut completed = false;
    while let Some(event) = stream.next().await {
        match event.unwrap().event {
            Some(Event::StepFailed(failure)) => panic!("{failure:?}"),
            Some(Event::Complete(_)) => completed = true,
            _ => {}
        }
    }
    completed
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
