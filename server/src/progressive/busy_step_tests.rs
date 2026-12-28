//! A step whose ask for a session finds its model's queue full (#4726).
//! The ask is refused with `TURBO_E_BUSY`, and the step says so: its
//! `step_failed` event, the layers it could not write and the scrape's
//! step count all carry `TURBO_E_BUSY`, as a unary call refused by the
//! same queue does. The same call is served once the queue has room.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio_stream::StreamExt as _;
use turbo_analysis_embed::encoder::RunGate;

use super::cache::CallScope;
use super::steps::heads::group::tests::fixture as heads;
use crate::api::TURBO_E_BUSY;
use crate::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use crate::metrics::package_tests::{gliner, gliner2};
use crate::priority::{MAX_QUEUE_DEPTH, PackageLanes, Priority};
use crate::proto::result::analysis_service_client::AnalysisServiceClient;
use crate::proto::result::analyze_progressive_event::Event;
use crate::proto::result::*;
use crate::{Serve, Server};

/// How long a test waits for something that must happen.
const PATIENCE: Duration = Duration::from_secs(120);

/// `bundle` served as `model` on the CPU with one session.
pub(super) async fn serve(bundle: PathBuf) -> Server {
    let runtime = crate::api::Runtime::create().unwrap();
    let cpu = (0..runtime.device_count().unwrap())
        .find(|&index| crate::api::field(&runtime.device_info(index).unwrap().backend) == "cpu")
        .unwrap();
    let model = ModelConfig {
        name: Some("model".into()),
        bundle: bundle.to_str().unwrap().into(),
        device: Device::Index(cpu),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    server
}

/// A call of the splitting steps and then `last`.
pub(crate) fn request(before: &[&str], last: &str) -> AnalyzePipelineRequest {
    let steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"].iter().chain(before).copied();
    AnalyzePipelineRequest {
        doc_id: "busy".into(),
        text: "Mary flew from Paris to Berlin.".into(),
        steps: steps.chain([last]).map(str::to_owned).collect(),
        ..Default::default()
    }
}

/// A call that ends with the entities the GLiNER package `model` finds.
pub(crate) fn entities_of(model: &str) -> AnalyzePipelineRequest {
    let schema =
        OpenSpanSchema { labels: vec!["person".into(), "location".into()], threshold: Some(0.0), ..Default::default() };
    AnalyzePipelineRequest {
        model: model.into(),
        open_span: Some(schema),
        ..request(&["turbo:subwords"], "turbo:gliner")
    }
}

/// A call that ends with the relations the GLiNER2 or GLiREL package
/// `model` finds.
pub(crate) fn relations_of(model: &str) -> AnalyzePipelineRequest {
    let schema = OpenRelationSchema {
        labels: vec![OpenRelationLabel { name: "near".into(), ..Default::default() }],
        threshold: Some(0.5),
        within_sentence: true,
    };
    AnalyzePipelineRequest {
        relation_model: model.into(),
        relations: Some(schema),
        ..request(&["turbo:entities"], "turbo:zero-shot-relations")
    }
}

/// One progressive call: its failed steps, and whether it completed.
pub(crate) async fn call(server: SocketAddr, request: AnalyzePipelineRequest) -> (Vec<AnalysisStepFailure>, bool) {
    let mut client = AnalysisServiceClient::connect(format!("http://{server}")).await.unwrap();
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let (mut failed, mut completed) = (Vec::new(), false);
    while let Some(event) = stream.next().await {
        match event.unwrap().event {
            Some(Event::StepFailed(failure)) => failed.push(failure),
            Some(Event::Complete(_)) => completed = true,
            _ => {}
        }
    }
    (failed, completed)
}

/// Returns once `depths` reads `(0, MAX_QUEUE_DEPTH)`: the bulk lane is
/// the whole queue.
async fn wait_for_a_full_queue(depths: impl Fn() -> (usize, usize)) {
    let until = Instant::now() + PATIENCE;
    while depths() != (0, MAX_QUEUE_DEPTH) {
        assert!(Instant::now() < until, "{:?} waiting, for a full bulk lane", depths());
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The call's one failed step is `step`, refused for now: the failure,
/// its sanitized error and every layer the step could not write say
/// `TURBO_E_BUSY`, and the message is a code name. A layer of a step
/// after it is skipped, as after any failed step.
fn assert_refused_for_now(server: &Server, failed: &[AnalysisStepFailure], step: &str, annotator: &str) {
    let [failure] = failed else { panic!("one failed step, got {failed:?}") };
    assert_eq!(failure.step_id, step);
    let wire = failure.failure.as_ref().unwrap();
    assert_eq!(
        (wire.turbo_code, wire.message.as_str()),
        (TURBO_E_BUSY, &*format!("step '{step}' failed: no session free"))
    );
    let busy = (LayerErrorKind::Busy as i32, TURBO_E_BUSY, annotator);
    let error = failure.error.as_ref().unwrap();
    assert_eq!((error.kind, error.turbo_code, error.annotator.as_str()), busy);
    let mut written = 0;
    for layer in &failure.layers {
        let error = layer.error.as_ref().unwrap();
        if layer.status == LayerWireStatus::Failed as i32 {
            assert_eq!((error.kind, error.turbo_code, error.annotator.as_str()), busy, "{layer:?}");
            written += 1;
        } else {
            let skipped = (LayerWireStatus::Skipped as i32, LayerErrorKind::Upstream as i32);
            assert_eq!((layer.status, error.kind), skipped, "{layer:?}");
        }
    }
    assert!(written > 0, "the step's own layers are in the event: {:?}", failure.layers);
    let counted =
        format!("turbo_kserve_steps_total{{step=\"{step}\",outcome=\"failed\",turbo_code=\"TURBO_E_BUSY\"}} 1");
    assert!(server.metrics().lines().any(|line| line == counted), "{counted} in\n{}", server.metrics());
}

/// With the one session of `server`'s model held and its queue full of
/// waiting asks, the call of `request` has its last step, `step`,
/// refused for now. Once the queue has emptied the same call is served.
async fn refused_then_served(server: Server, request: AnalyzePipelineRequest, step: &str) {
    let request = || AnalyzePipelineRequest { model: "model".into(), ..request.clone() };
    let held = server.hold("model").unwrap();
    // Each waiting ask gives the session back as soon as it is given it.
    let waiting: Vec<_> = (0..MAX_QUEUE_DEPTH)
        .map(|_| {
            let ask = server.hold_in_lane("model", Priority::Bulk).unwrap();
            tokio::spawn(async move { drop(ask.await.map_err(|refused| refused.message).expect("the session")) })
        })
        .collect();
    wait_for_a_full_queue(|| server.priority_queue_depths("model").unwrap()).await;

    let (failed, _) = call(server.local_addr(), request()).await;
    assert_refused_for_now(&server, &failed, step, step);
    assert_eq!(server.priority_queue_depths("model").unwrap(), (0, MAX_QUEUE_DEPTH), "the refused ask joined no lane");

    drop(held);
    for ask in waiting {
        tokio::time::timeout(PATIENCE, ask).await.expect("a queued ask is served").unwrap();
    }
    assert_eq!(call(server.local_addr(), request()).await, (Vec::new(), true), "the same call, with room to wait");
    server.stop().await;
}

/// An embedding step asks its model's queue for the session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_embedding_step_refused_by_a_full_queue_fails_busy() {
    let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle");
    let step = "turbo:sentence-vectors";
    refused_then_served(serve(tiny).await, request(&["turbo:subwords"], step), step).await;
}

/// A tagging head step reads the model's shared word encoder, which
/// asks the same queue (#4756).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tagging_head_step_refused_by_a_full_queue_fails_busy() {
    let heads = heads::bundle("busy-step", |_| {});
    let step = "turbo-tagger:pos";
    refused_then_served(serve(heads.to_path_buf()).await, request(&[], step), step).await;
}

/// A source sentence boundary head reads rows of its own from that
/// word encoder when the call has subwords already.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_source_sentence_head_step_refused_by_a_full_queue_fails_busy() {
    let heads = heads::bundle("busy-source-sentences", |m| {
        let mut source = heads::sentence_head();
        source["kind"] = serde_json::json!("HEAD_SOURCE_SENTENCE_BOUNDARY_V1");
        m["heads"] = serde_json::json!([source, heads::heads()[0].clone()]);
    });
    let step = "turbo-tagger:sentences";
    // The head writes the sentences itself, so no sentence step runs first.
    let mut request = request(&["turbo:subwords"], step);
    request.steps.remove(0);
    refused_then_served(serve(heads.to_path_buf()).await, request, step).await;
}

/// The one session of `lanes` held and its queue full of waiting asks:
/// what [`Full::release`] ends.
struct Full {
    lanes: Arc<PackageLanes>,
    cancel: Arc<AtomicBool>,
    waiting: Vec<std::thread::JoinHandle<bool>>,
    release: std::sync::mpsc::Sender<()>,
    holder: std::thread::JoinHandle<()>,
}

impl Full {
    async fn of(lanes: &Arc<PackageLanes>) -> Full {
        let (entered, is_held) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let holder = {
            let lanes = Arc::clone(lanes);
            std::thread::spawn(move || {
                let _held = lanes.admit().map_err(|refused| refused.message).expect("the idle session");
                entered.send(()).unwrap();
                let _ = released.recv_timeout(PATIENCE);
            })
        };
        is_held.recv_timeout(PATIENCE).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let waiting = (0..MAX_QUEUE_DEPTH)
            .map(|_| {
                let (lanes, cancel) = (Arc::clone(lanes), Arc::clone(&cancel));
                std::thread::spawn(move || {
                    let _call = CallScope::new(Priority::Bulk, cancel).enter();
                    lanes.admit().is_ok()
                })
            })
            .collect();
        wait_for_a_full_queue(|| lanes.queue_depths()).await;
        Full { lanes: Arc::clone(lanes), cancel, waiting, release, holder }
    }

    /// Ends every wait without a session, then gives the held one back.
    fn release(self) {
        self.cancel.store(true, Ordering::Relaxed);
        for ask in self.waiting {
            assert!(!ask.join().unwrap(), "a cancelled wait takes no session");
        }
        self.release.send(()).unwrap();
        self.holder.join().unwrap();
        assert_eq!(self.lanes.queue_depths(), (0, 0));
    }
}

/// The same for a package's encoder runs: with a GLiNER package's one
/// session held and its queue full, a `turbo:gliner` step is refused for
/// now, and so is a `turbo:zero-shot-relations` step on a GLiNER2
/// package. The package's series counts each refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_package_step_refused_by_a_full_queue_fails_busy() {
    let cases = [
        (gliner::package_with_core(), "turbo:gliner", entities_of("model")),
        (gliner2::package_with_core(), "turbo:zero-shot-relations", relations_of("model")),
    ];
    for (package, step, request) in cases {
        let server = serve(package).await;
        let lanes = Arc::clone(server.state.listing()[0].package_lanes.get().expect("the package's lanes"));
        let full = Full::of(&lanes).await;

        let (failed, _) = call(server.local_addr(), request.clone()).await;
        assert_refused_for_now(&server, &failed, step, step);
        let refused =
            "turbo_kserve_model_session_requests_total{model=\"model\",priority=\"interactive\",outcome=\"busy\"} 1";
        assert!(server.metrics().lines().any(|line| line == refused), "{refused} in\n{}", server.metrics());

        full.release();
        assert_eq!(call(server.local_addr(), request).await, (Vec::new(), true), "{step}, with room to wait");
        server.stop().await;
    }
}
