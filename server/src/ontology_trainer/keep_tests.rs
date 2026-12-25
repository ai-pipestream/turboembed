//! When the evidence store's file is written, and what a failed write leaves.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use turbo_entity_linker::vocabulary_capture::VocabularyEvidenceStore;

use super::super::OntologyTrainerRuntime;
use super::Keeper;
use crate::proto::result::{OffsetMode, TypedDocumentResult};
use crate::proto::sink::DocumentSinkItem;
use crate::state::State;

fn runtime(tag: &str) -> (turbo_scratch::Scratch, Arc<OntologyTrainerRuntime>) {
    let dir = std::env::temp_dir().join(format!("turbo-ontology-keep-{tag}-{}", std::process::id()));
    let dir = turbo_scratch::Scratch::at(dir);
    let runtime = OntologyTrainerRuntime::open(Some(&dir.path().to_path_buf())).unwrap();
    (dir, runtime)
}

/// Hands `n` documents the store does not hold yet to it as the sink does.
fn feed(runtime: &Arc<OntologyTrainerRuntime>, n: u64) {
    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let held = runtime.lock().store.documents_ingested();
    for i in held..held + n {
        let typed = TypedDocumentResult {
            doc_id: format!("doc-{i}"),
            raw_text: "The solar inverter feeds the busbar.".into(),
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        };
        runtime.ingest_sink_item(&state, &DocumentSinkItem { typed: Some(typed), ..Default::default() });
    }
}

/// The documents in the store kept at `file`, `None` when there is no file.
fn kept(file: &Path) -> Option<u64> {
    file.exists().then(|| VocabularyEvidenceStore::load_from_path(file).unwrap().documents_ingested())
}

/// Every document once rewrote the whole file, so the bytes written for one
/// document grew with the store.
#[test]
fn a_document_writes_nothing_and_one_save_holds_them_all() {
    let (dir, runtime) = runtime("cost");
    let file = dir.join("evidence.tevs");
    feed(&runtime, 50);
    assert_eq!(kept(&file), None, "a document must not write the store");
    runtime.save();
    assert_eq!(kept(&file), Some(50));

    // Nothing new: the file is not written again.
    std::fs::remove_file(&file).unwrap();
    runtime.save();
    assert_eq!(kept(&file), None, "an unchanged store is not written");
    feed(&runtime, 1);
    runtime.save();
    assert_eq!(kept(&file), Some(51));
}

#[test]
fn a_failed_save_is_reported_and_made_up_for() {
    let (dir, runtime) = runtime("failed");
    let file = dir.join("evidence.tevs");
    let status = || OntologyTrainerRuntime::status_snapshot(&runtime.lock());
    feed(&runtime, 2);
    runtime.save();
    assert_eq!(status().snapshot_error, None);

    // The name the snapshot is written under first is taken by a directory.
    let tmp = dir.join("evidence.tevs.tmp");
    std::fs::create_dir(&tmp).unwrap();
    feed(&runtime, 3);
    runtime.save();
    let error = status().snapshot_error.expect("the failed save is in the status");
    assert!(!error.is_empty() && !error.contains("evidence.tevs"), "a reason and no path: {error}");
    assert_eq!(kept(&file), Some(2), "the snapshot before stays");

    std::fs::remove_dir(&tmp).unwrap();
    runtime.save();
    assert_eq!((status().snapshot_error, kept(&file)), (None, Some(5)), "the next save holds what the failed one lost");
}

/// The task saves while the server runs: what a killed server loses is what
/// came in since the last save, not everything since the start.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_task_saves_while_documents_come_in() {
    let (dir, runtime) = runtime("task");
    let file = dir.join("evidence.tevs");
    let mut keeper = Keeper::start(Arc::clone(&runtime));
    for total in [1, 41] {
        feed(&runtime, if total == 1 { 1 } else { 40 });
        let began = Instant::now();
        while kept(&file) != Some(total) {
            assert!(began.elapsed() < Duration::from_secs(60), "{total} documents were never saved: {:?}", kept(&file));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    // The stop saves at once what came in last.
    feed(&runtime, 1);
    keeper.stop().await;
    assert_eq!(kept(&file), Some(42));
}

/// Without a directory the store stays in memory, and nothing is said about it.
#[tokio::test]
async fn a_store_without_a_directory_has_no_error_to_report() {
    let runtime = OntologyTrainerRuntime::open(None).unwrap();
    let mut keeper = Keeper::start(Arc::clone(&runtime));
    feed(&runtime, 2);
    keeper.stop().await;
    let status = OntologyTrainerRuntime::status_snapshot(&runtime.lock());
    assert_eq!((status.documents_ingested, status.snapshot_error), (2, None));
}
