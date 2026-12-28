//! The files of the revisions and settings: how many there are, what a failed
//! write leaves, and what a damaged one does to a start.

use std::path::Path;
use std::sync::Arc;

use turbo_analysis::ModelRef;
use turbo_entity_linker::vocabulary_capture::{
    ConceptEmbeddingSet, OntologyRevision, OntologySchemeHeader, PiiFilterConfig,
};

use super::super::{MAX_STORED_REVISIONS, OntologyTrainerRuntime};

fn open(dir: &Path) -> Result<Arc<OntologyTrainerRuntime>, String> {
    OntologyTrainerRuntime::open(Some(&dir.to_path_buf()))
}

fn scratch(tag: &str) -> turbo_scratch::Scratch {
    turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("ontology-records-{tag}-{}", std::process::id())))
}

fn push(runtime: &OntologyTrainerRuntime, id: &str, snapshot_version: u64) {
    let scheme_id = "https://example.org/skos#Scheme".to_owned();
    let revision = OntologyRevision {
        revision_id: id.to_owned(),
        parent_revision_id: None,
        snapshot_version,
        pii_filter: PiiFilterConfig::default(),
        scheme: OntologySchemeHeader {
            scheme_id: scheme_id.clone(),
            namespace: "https://example.org/skos#".into(),
            pref_labels: Vec::new(),
            categories: Vec::new(),
            first_seen_epoch_day: None,
            last_seen_epoch_day: None,
        },
        concepts: Vec::new(),
    };
    let model = ModelRef { id: "m".into(), revision: "1".into(), sha256: String::new() };
    let embeddings = ConceptEmbeddingSet {
        revision_id: id.to_owned(),
        scheme_id,
        model,
        dim: 2,
        l2_normalized: true,
        entries: Vec::new(),
    };
    runtime.lock().push_revision(revision, embeddings);
}

/// The id and the snapshot version of each stored revision, in order.
fn stored(runtime: &OntologyTrainerRuntime) -> Vec<(String, u64)> {
    let inner = runtime.lock();
    inner.revisions.iter().map(|r| (r.trained.0.revision_id.clone(), r.trained.0.snapshot_version)).collect()
}

fn files(dir: &Path) -> usize {
    std::fs::read_dir(dir.join("revisions")).unwrap().count()
}

#[test]
fn the_oldest_revision_goes_from_disk_as_from_memory() {
    let dir = scratch("oldest");
    let runtime = open(dir.path()).unwrap();
    for i in 0..MAX_STORED_REVISIONS as u64 + 3 {
        push(&runtime, &format!("rev-{i}"), i);
        runtime.save_records();
    }
    // One trained again under its id keeps its place.
    push(&runtime, "rev-10", 999);
    runtime.save_records();
    let expected = stored(&runtime);
    assert_eq!((expected.len(), files(dir.path())), (MAX_STORED_REVISIONS, MAX_STORED_REVISIONS));
    assert_eq!((&expected[0], &expected[7]), (&("rev-3".into(), 3), &("rev-10".into(), 999)));

    let again = open(dir.path()).unwrap();
    assert_eq!(stored(&again), expected);
    push(&again, "next", 1_000);
    again.save_records();
    assert_eq!(stored(&open(dir.path()).unwrap()).last().unwrap().0, "next");
}

#[test]
fn a_revision_that_could_not_be_written_is_reported_and_written_later() {
    let dir = scratch("failed");
    let runtime = open(dir.path()).unwrap();
    let error = || OntologyTrainerRuntime::status_snapshot(&runtime.lock()).snapshot_error;
    // The name of the directory is taken by a file.
    std::fs::write(dir.join("revisions"), b"").unwrap();
    push(&runtime, "kept", 1);
    runtime.save_records();
    let said = error().expect("the failed write is in the status");
    assert!(!said.contains("revisions"), "a reason and no path: {said}");
    assert!(runtime.lock().records_unsaved());

    std::fs::remove_file(dir.join("revisions")).unwrap();
    runtime.save();
    assert_eq!(error(), None);
    assert_eq!(stored(&open(dir.path()).unwrap()), [("kept".to_owned(), 1)]);
}

/// Starting without a damaged revision would drop it, and the next run would
/// build on an older one. The start is refused and names the file.
#[test]
fn a_damaged_file_refuses_the_start_and_is_named() {
    let dir = scratch("damaged");
    let runtime = open(dir.path()).unwrap();
    push(&runtime, "whole", 1);
    runtime.save_records();
    let file = std::fs::read_dir(dir.join("revisions")).unwrap().next().unwrap().unwrap().path();
    let bytes = std::fs::read(&file).unwrap();
    std::fs::write(&file, &bytes[..bytes.len() / 2]).unwrap();
    let refused = open(dir.path()).err().expect("half a revision is refused");
    assert!(refused.contains(&*file.to_string_lossy()), "{refused}");
}
