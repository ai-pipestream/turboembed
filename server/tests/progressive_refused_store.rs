//! A step whose store is refused fails in `AnalyzeDocumentProgressive`:
//! the call names the refusal and the step counts as failed, not as a
//! step that declined. The document is a real one whose tokens arrive
//! skipped; no test annotators or fault hooks are used.

use tokio_stream::StreamExt;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Key, Provenance};
use turbo_analysis_layers::Tokens;
use turbo_kserve::api::TURBO_E_INVALID_STATE;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, LayerWireStatus};
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

const REFUSED: [&str; 2] = ["turbo-tokenize:uax29-untyped", "turbo-stem:terms"];

/// The step series of a metrics page, as the page writes them.
fn step_series(metrics: &str) -> Vec<&str> {
    metrics.lines().filter_map(|l| l.strip_prefix("turbo_kserve_steps_total")).collect()
}

fn series(step: &str, outcome: &str) -> String {
    format!("{{step=\"{step}\",outcome=\"{outcome}\",turbo_code=\"TURBO_E_INVALID_STATE\"}} 1")
}

/// The tokens arrive skipped, so the tokenizer's own cannot be stored:
/// the call names the refusal, the layer stays as it came, and the
/// stemmer after it is skipped under that failure's status.
#[tokio::test]
async fn a_step_whose_store_is_refused_counts_as_failed_and_not_as_a_decline() {
    let mut initial = Document::new("Ann went home.");
    initial.skip(Key::<Tokens>::DEFAULT.id(), "upstream declined".into(), Provenance::by("test:tokens")).unwrap();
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
        initial_graph: export(&initial, codecs()).unwrap().to_bytes().unwrap(),
        steps: REFUSED.iter().map(|s| (*s).to_owned()).collect(),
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
    assert_eq!(failed, [(REFUSED[0].to_owned(), Some(TURBO_E_INVALID_STATE), vec![REFUSED[1].to_owned()])]);
    let complete = complete.expect("a complete graph");
    for layer in ["turbo:tokens", "turbo:terms"] {
        assert!(
            complete.layers.iter().any(|l| l.layer == layer && l.status == LayerWireStatus::Skipped as i32),
            "{layer}: {:?}",
            complete.layers
        );
    }
    assert_eq!(step_series(&metrics), [series(REFUSED[1], "skipped"), series(REFUSED[0], "failed")]);
}
