//! Automatic training runs beside the stream that reaches the interval, and
//! what was trained and configured is there after a restart.

use std::path::Path;
use std::time::{Duration, Instant};

use turbo_analysis::Document;
use turbo_analysis::export::export;
use turbo_kserve::Server;
use turbo_kserve::proto::ontology::{
    ConfigureOntologyEvidenceRequest, GetOntologyRevisionRequest, GetOntologyRevisionResponse,
    ListOntologyRevisionsRequest, OntologyRevisionSummary, OntologyTrainerConfig, TrainOntologyRequest,
    VocabularyEvidenceStatus,
};
use turbo_kserve::proto::result::LoadBundleRequest;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::sink::DocumentSinkItem;
use turbo_kserve::proto::sink::turbo_sink_service_client::TurboSinkServiceClient;
use turbo_kserve::results::document::codecs;

use super::helpers::{SERVED_GPU_LOCK, requested_device_name, test_embed_bundle};
use super::kept_store::{client, feed, scratch, status, trainer};

/// A trainer on `dir` with the embedding bundle loaded.
async fn trainer_with_model(dir: &Path) -> (Server, String) {
    let (server, uri) = trainer(dir).await;
    let request = LoadBundleRequest {
        name: "embed".into(),
        bundle: test_embed_bundle().to_string_lossy().into_owned(),
        sessions: 1,
        device_name: requested_device_name(),
        ..Default::default()
    };
    AnalysisServiceClient::connect(uri.clone()).await.unwrap().load_bundle(request).await.unwrap();
    (server, uri)
}

fn config() -> OntologyTrainerConfig {
    OntologyTrainerConfig {
        scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
        min_term_count: 1,
        min_doc_frequency: 1,
        ..Default::default()
    }
}

fn every(documents: u64) -> ConfigureOntologyEvidenceRequest {
    ConfigureOntologyEvidenceRequest {
        auto_train_document_interval: documents,
        auto_train_model: Some("embed".into()),
        auto_train_config: Some(config()),
        ..Default::default()
    }
}

/// Streams one document of `words` words that no other has, without layers.
async fn feed_words(uri: &str, id: &str, words: usize) {
    let text: String = (0..words).map(|i| format!("{id}part{i} ")).collect();
    let graph = export(&Document::new(text.as_str()), codecs()).unwrap().to_bytes().unwrap();
    let item = DocumentSinkItem { doc_id: id.into(), graph, ..Default::default() };
    let mut sink = TurboSinkServiceClient::connect(uri.to_owned()).await.unwrap();
    let summary = sink.stream_documents(tokio_stream::iter([item])).await.unwrap().into_inner();
    assert_eq!((summary.accepted_count, summary.rejected_count), (1, 0), "{:?}", summary.errors);
}

pub(super) async fn status_with_revisions(uri: &str, revisions: u64) -> VocabularyEvidenceStatus {
    let began = Instant::now();
    loop {
        let now = status(uri).await;
        if now.revisions_count >= revisions {
            return now;
        }
        assert!(began.elapsed() < Duration::from_secs(120), "{revisions} revisions never came: {now:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn revisions(uri: &str) -> Vec<OntologyRevisionSummary> {
    client(uri).await.list_ontology_revisions(ListOntologyRevisionsRequest {}).await.unwrap().into_inner().revisions
}

async fn revision(uri: &str, id: &str) -> GetOntologyRevisionResponse {
    let request = GetOntologyRevisionRequest { revision_id: id.into(), include_embeddings: true };
    client(uri).await.get_ontology_revision(request).await.unwrap().into_inner()
}

/// Six hundred words are some eighteen hundred terms, which take far longer to
/// train on than a call takes.
#[tokio::test]
async fn a_stream_does_not_wait_for_the_automatic_run_it_starts() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let dir = scratch("automatic");
    let (server, uri) = trainer_with_model(dir.path()).await;
    client(&uri).await.configure_ontology_evidence(every(1)).await.unwrap();

    feed_words(&uri, "first", 600).await;
    let running = status(&uri).await;
    assert_eq!((running.documents_ingested, running.revisions_count), (1, 0), "the stream waited for the run");
    feed_words(&uri, "second", 3).await;
    let running = status(&uri).await;
    assert_eq!((running.documents_ingested, running.revisions_count), (2, 0), "the next stream waited for the run");

    // The interval was reached again during the run, so another one follows
    // it, over both documents and built on the first.
    let done = status_with_revisions(&uri, 2).await;
    assert_eq!((done.documents_ingested, done.auto_train_error), (2, None));
    let listed = revisions(&uri).await;
    assert_eq!(listed[1].parent_revision_id.as_ref(), Some(&listed[0].revision_id));
    assert_eq!(listed[1].snapshot_version, done.snapshot_version);
    server.stop().await;
}

/// A run in progress has read the evidence under the settings of its start.
/// New settings, a stricter PII filter among them, end what it may publish.
#[tokio::test]
async fn a_run_that_was_going_when_the_settings_changed_publishes_nothing() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let dir = scratch("reconfigured");
    let (server, uri) = trainer_with_model(dir.path()).await;
    client(&uri).await.configure_ontology_evidence(every(1)).await.unwrap();
    feed_words(&uri, "first", 600).await;
    client(&uri).await.configure_ontology_evidence(every(1)).await.unwrap();
    assert_eq!(status(&uri).await.revisions_count, 0, "the run is over before the settings changed");
    feed_words(&uri, "second", 3).await;
    let done = status_with_revisions(&uri, 1).await;
    // The one revision there is was trained on both documents.
    assert_eq!(revisions(&uri).await[0].snapshot_version, done.snapshot_version);
    server.stop().await;
}

#[tokio::test]
async fn revisions_and_automatic_settings_are_there_after_a_restart() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let dir = scratch("revisions");
    let (server, uri) = trainer_with_model(dir.path()).await;
    client(&uri).await.configure_ontology_evidence(every(3)).await.unwrap();
    feed(&uri, 3).await;
    status_with_revisions(&uri, 1).await;
    let mut named = config();
    named.revision_id = Some("by-hand".into());
    let request = TrainOntologyRequest { model: "embed".into(), config: Some(named), ..Default::default() };
    client(&uri).await.train_ontology(request).await.unwrap();
    feed(&uri, 1).await;

    let before = (status(&uri).await, revisions(&uri).await);
    assert_eq!((before.0.auto_train_document_interval, before.1.len()), (3, 2));
    let mut kept = Vec::new();
    for summary in &before.1 {
        kept.push(revision(&uri, &summary.revision_id).await);
    }
    assert!(kept.iter().all(|r| r.embeddings.as_ref().is_some_and(|e| !e.entries.is_empty())));
    server.stop().await;

    let (server, uri) = trainer_with_model(dir.path()).await;
    assert_eq!((status(&uri).await, revisions(&uri).await), before);
    for (summary, kept) in before.1.iter().zip(&kept) {
        assert_eq!(&revision(&uri, &summary.revision_id).await, kept);
    }

    // One document was counted towards the interval before the restart. Two
    // more reach it, and the run builds on the last revision.
    feed(&uri, 2).await;
    status_with_revisions(&uri, 3).await;
    let last = revisions(&uri).await.pop().unwrap();
    assert_eq!(last.parent_revision_id.as_deref(), Some("by-hand"));
    server.stop().await;
}
