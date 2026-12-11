//! A step whose store is refused fails in `AnalyzeDocumentProgressive`:
//! the call names the refusal and the step counts as failed, not as a
//! step that declined. The document is a real one whose tokens arrive
//! skipped; no test annotators or fault hooks are used.

#![cfg(feature = "full")]

use tokio_stream::StreamExt;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Key, Provenance};
use turbo_analysis_layers::{Structure, Tokens};
use turbo_kserve::api::TURBO_E_INVALID_STATE;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, DocumentGraphResponse, LayerWireStatus};
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

const REFUSED: [&str; 2] = ["turbo-tokenize:uax29-untyped", "turbo-stem:terms"];
const STRUCTURE: &str = "turbo-structure:blocks";

/// A failed step of a call: its name, its code, the steps skipped for it.
type Failed = (String, Option<i32>, Vec<String>);

/// The step series of a metrics page, as the page writes them.
fn step_series(metrics: &str) -> Vec<&str> {
    metrics.lines().filter_map(|l| l.strip_prefix("turbo_kserve_steps_total")).collect()
}

fn series(step: &str, outcome: &str) -> String {
    format!("{{step=\"{step}\",outcome=\"{outcome}\",turbo_code=\"TURBO_E_INVALID_STATE\"}} 1")
}

/// One call over `initial` with `steps`: the failed steps in the order
/// their events came, the complete graph, and the metrics page after.
async fn call(initial: &Document, steps: &[&str]) -> (Vec<Failed>, DocumentGraphResponse, String) {
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![],
        8 * 1024 * 1024,
        Serve { admin: true, ..Default::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let request = AnalyzePipelineRequest {
        initial_graph: export(initial, codecs()).unwrap().to_bytes().unwrap(),
        steps: steps.iter().map(|s| (*s).to_owned()).collect(),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut failed = Vec::new();
    let mut complete = None;
    while let Some(event) = stream.next().await {
        match event.unwrap().event.unwrap() {
            Event::StepFailed(f) => failed.push((f.step_id, f.failure.map(|e| e.turbo_code), f.skipped_dependents)),
            Event::Complete(c) => complete = Some(c),
            Event::Started(_) | Event::LayersReady(_) | Event::Receipt(_) => {}
        }
    }
    let metrics = server.metrics();
    server.stop().await;
    (failed, complete.expect("a complete graph"), metrics)
}

/// A document whose tokens arrive skipped.
fn skipped_tokens() -> Document {
    let mut initial = Document::new("Ann went home.");
    initial.skip(Key::<Tokens>::DEFAULT.id(), "upstream declined".into(), Provenance::by("test:tokens")).unwrap();
    initial
}

/// The tokens arrive skipped, so the tokenizer's own cannot be stored:
/// the call names the refusal, the layer stays as it came, and the
/// stemmer after it is skipped under that failure's status.
#[tokio::test]
async fn a_step_whose_store_is_refused_counts_as_failed_and_not_as_a_decline() {
    let (failed, complete, metrics) = call(&skipped_tokens(), &REFUSED).await;
    assert_eq!(failed, [(REFUSED[0].to_owned(), Some(TURBO_E_INVALID_STATE), vec![REFUSED[1].to_owned()])]);
    for layer in ["turbo:tokens", "turbo:terms"] {
        assert!(
            complete.layers.iter().any(|l| l.layer == layer && l.status == LayerWireStatus::Skipped as i32),
            "{layer}: {:?}",
            complete.layers
        );
    }
    assert_eq!(step_series(&metrics), [series(REFUSED[1], "skipped"), series(REFUSED[0], "failed")]);
}

/// The stemmer is skipped for the tokenizer, whose tokens it reads, and
/// the call says so whether or not another step fails beside it. With
/// the structure arriving skipped too, the structure step's store is
/// refused as well: it fails, and names no step, since none that is
/// skipped reads the structure.
#[tokio::test]
async fn a_failed_step_names_only_the_steps_skipped_for_it() {
    let steps = [STRUCTURE, REFUSED[0], REFUSED[1]];
    let tokenizer = (REFUSED[0].to_owned(), Some(TURBO_E_INVALID_STATE), vec![REFUSED[1].to_owned()]);
    let (failed, ..) = call(&skipped_tokens(), &steps).await;
    assert_eq!(failed, std::slice::from_ref(&tokenizer));

    let mut initial = skipped_tokens();
    initial.skip(Key::<Structure>::DEFAULT.id(), "upstream declined".into(), Provenance::by("test:structure")).unwrap();
    let (mut failed, _, metrics) = call(&initial, &steps).await;
    failed.sort();
    assert_eq!(failed, [(STRUCTURE.to_owned(), Some(TURBO_E_INVALID_STATE), vec![]), tokenizer]);
    let mut counted = step_series(&metrics);
    counted.sort_unstable();
    assert_eq!(counted, [series(REFUSED[1], "skipped"), series(STRUCTURE, "failed"), series(REFUSED[0], "failed")]);
}
