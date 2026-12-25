//! Which settings an automatic run is under.

use std::sync::Arc;

use super::super::OntologyTrainerRuntime;
use super::super::records::AutoSettings;
use crate::proto::ontology::{ConfigureOntologyEvidenceRequest, OntologyTrainerConfig};
use crate::proto::result::{OffsetMode, TypedDocumentResult};
use crate::proto::sink::DocumentSinkItem;
use crate::state::State;

/// A trainer that runs after every document, on a model that is not loaded:
/// its run fails at once and says so.
fn after_every_document() -> Arc<OntologyTrainerRuntime> {
    let runtime = OntologyTrainerRuntime::open(None).unwrap();
    let request = ConfigureOntologyEvidenceRequest {
        auto_train_document_interval: 1,
        auto_train_model: Some("not-loaded".into()),
        auto_train_config: Some(OntologyTrainerConfig {
            scheme_id: "https://example.org/skos#Scheme".into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let settings = AutoSettings::from_request(&request).unwrap();
    runtime.lock().set_auto_train(request, settings);
    runtime
}

/// Hands one document to the trainer as the sink does.
fn feed(runtime: &Arc<OntologyTrainerRuntime>) {
    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let typed = TypedDocumentResult {
        doc_id: "a".into(),
        raw_text: "The solar inverter feeds the busbar.".into(),
        offsets: OffsetMode::Utf8 as i32,
        ..Default::default()
    };
    runtime.ingest_sink_item(&state, &DocumentSinkItem { typed: Some(typed), ..Default::default() });
}

/// The thread of a run once took its settings when it got to run. Settings
/// that changed right behind the document were then the run's own, and it
/// published, or failed, under settings that had not called for it.
#[tokio::test]
async fn a_run_is_under_the_settings_of_the_document_that_started_it() {
    let runtime = after_every_document();
    feed(&runtime);
    assert_eq!(runtime.lock().last_auto_train_docs, 1, "the run is taken by the document that starts it");
    runtime.finish_runs().await;
    assert!(runtime.lock().auto_train_error.is_some(), "a run on a model that is not loaded says so");

    let runtime = after_every_document();
    feed(&runtime);
    // As ConfigureOntologyEvidence does.
    runtime.lock().auto.settings += 1;
    runtime.finish_runs().await;
    assert_eq!(runtime.lock().auto_train_error, None, "the run was under the settings that came after it");
}
