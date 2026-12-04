//! `PersistIndex` writes only a snapshot `CreateIndex` can load back
//! (#3000).

use std::sync::Arc;

use turbo_scratch::Scratch;

use crate::api::TURBO_E_CAPACITY;
use crate::search::registry::{HybridIndex, RetainedDocument};
use crate::search::retry_tests::spec;
use crate::search::snapshot::{load_index_from_dir, persist_index_to_dir};
use crate::state::State;

const LIMIT: usize = 128 << 20;

fn index_with_text(len: usize) -> HybridIndex {
    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let mut ix = HybridIndex::empty(&state, spec("big", 64)).unwrap();
    ix.docs.push(RetainedDocument {
        doc_id: "d".into(),
        text: "a".repeat(len),
        graph: Vec::new(),
        raw_chunks: Vec::new(),
        chunks: Vec::new(),
        attributes: Default::default(),
        layout_boxes: Vec::new(),
    });
    ix
}

#[test]
fn a_snapshot_over_the_load_limit_is_refused_and_nothing_is_written() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-snapshot-size-{}", std::process::id())));
    let e = persist_index_to_dir(&index_with_text(LIMIT), dir.path(), "big.snap").unwrap_err();
    assert_eq!(e.code, TURBO_E_CAPACITY, "{e:?}");
    assert!(e.message.contains("max_snapshot_bytes"), "{e:?}");
    assert_eq!(std::fs::read_dir(dir.path()).map(Iterator::count).unwrap_or(0), 0, "a refused snapshot left a file");

    // Whatever is persisted loads back.
    let written = persist_index_to_dir(&index_with_text(LIMIT - 4096), dir.path(), "fits.snap").unwrap();
    assert!(written <= LIMIT as u64, "{written}");
    let loaded = load_index_from_dir(dir.path(), "fits.snap", None, true).unwrap();
    assert_eq!(loaded.docs[0].text.len(), LIMIT - 4096);
}
