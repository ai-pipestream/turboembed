use std::sync::Arc;

use crate::api::{TURBO_E_BUNDLE_INTEGRITY, TURBO_E_INVALID_ARGUMENT};
use crate::deadline::Deadline;
use crate::priority::Priority;
use crate::proto::search::{
    ChunkInput, IndexDocumentRequest, IndexDocumentsResponse, SparseEntryProto, TokenVectorInput,
};
use crate::search::SearchRegistry;
use crate::search::exec::run_index_documents;
use crate::search::retry_tests::{doc, spec};
use crate::search::snapshot::{decode_snapshot, encode_snapshot, load_index_from_dir, persist_index_to_dir};
use crate::state::State;

fn fixture() -> (Arc<SearchRegistry>, Arc<State>) {
    let registry = Arc::new(SearchRegistry::new());
    let state = Arc::new(State::new(vec![], vec![]));
    let index = crate::search::registry::HybridIndex::empty(&state, spec("s", 64)).unwrap();
    registry.publish_new(index, &Deadline::none()).unwrap();
    (registry, state)
}

async fn submit(
    registry: &Arc<SearchRegistry>,
    state: &Arc<State>,
    chunk: ChunkInput,
) -> crate::api::Result<IndexDocumentsResponse> {
    run_index_documents(
        registry.clone(),
        state.clone(),
        vec![IndexDocumentRequest { chunks: vec![chunk], ..doc("s", "d", "aéx!") }],
        Priority::Interactive,
        Deadline::none(),
    )
    .await
}

#[tokio::test]
async fn snapshot_entry_spans_must_be_inside_the_chunk_on_utf8_boundaries() {
    let (registry, state) = fixture();
    let term =
        SparseEntryProto { term_id: 1, weight: 1.0, has_span: true, span_start: 1, span_end: 3, ..Default::default() };
    let mut values = vec![0.0; 8];
    values[0] = 1.0;
    let token = TokenVectorInput { values, has_span: true, span_start: 1, span_end: 3 };
    let chunk = ChunkInput {
        span_start: 1,
        span_end: 4,
        sparse_terms: vec![term.clone()],
        token_vectors: vec![token.clone()],
        ..Default::default()
    };
    submit(&registry, &state, chunk).await.unwrap();
    let (_, ix) = registry.resolve_index("s").unwrap();
    let original = encode_snapshot(&ix.read().unwrap());
    let loaded = decode_snapshot(&original).unwrap();
    assert_eq!(loaded.chunks[0].sparse_terms, [term]);
    assert_eq!(loaded.chunks[0].token_vectors, [token]);

    for place in ["stored chunk", "raw chunk", "retained chunk"] {
        for (start, end) in [(3, 1), (0, 1), (3, 5), (2, 3), (1, 6)] {
            for kind in ["sparse_term", "token_vector"] {
                let mut loaded = decode_snapshot(&original).unwrap();
                let (sparse, tokens) = match place {
                    "stored chunk" => {
                        let chunk = &mut loaded.chunks[0];
                        (&mut chunk.sparse_terms, &mut chunk.token_vectors)
                    }
                    _ => {
                        let d = &mut loaded.docs[0];
                        let chunk = if place == "raw chunk" { &mut d.raw_chunks[0] } else { &mut d.chunks[0] };
                        (&mut chunk.sparse_terms, &mut chunk.token_vectors)
                    }
                };
                if kind == "sparse_term" {
                    sparse[0].span_start = start;
                    sparse[0].span_end = end;
                } else {
                    tokens[0].span_start = start;
                    tokens[0].span_end = end;
                }
                let err = decode_snapshot(&encode_snapshot(&loaded))
                    .err()
                    .unwrap_or_else(|| panic!("{place} {kind} {start}..{end} must be refused"));
                assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY);
                assert!(err.message.contains(place) && err.message.contains(kind), "{}", err.message);
            }
        }
    }
}

#[tokio::test]
async fn ingest_refuses_invalid_entry_spans_without_committing() {
    let (registry, state) = fixture();
    let (_, index) = registry.resolve_index("s").unwrap();
    let valid_term =
        SparseEntryProto { term_id: 1, weight: 1.0, has_span: true, span_start: 1, span_end: 3, ..Default::default() };
    let valid_token = TokenVectorInput {
        values: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        has_span: true,
        span_start: 1,
        span_end: 3,
    };
    let chunk = ChunkInput {
        span_start: 1,
        span_end: 4,
        sparse_terms: vec![
            valid_term.clone(),
            SparseEntryProto { span_start: 9, span_end: 0, has_span: false, ..valid_term },
        ],
        token_vectors: vec![
            valid_token.clone(),
            TokenVectorInput { span_start: 9, span_end: 0, has_span: false, ..valid_token },
        ],
        ..Default::default()
    };
    let before = encode_snapshot(&index.read().unwrap());
    for kind in ["sparse_term", "token_vector"] {
        for (start, end) in [(3, 1), (0, 1), (3, 5), (2, 3), (1, 2), (1, 6)] {
            let mut invalid = chunk.clone();
            if kind == "sparse_term" {
                invalid.sparse_terms[0].span_start = start;
                invalid.sparse_terms[0].span_end = end;
            } else {
                invalid.token_vectors[0].span_start = start;
                invalid.token_vectors[0].span_end = end;
            }
            let err = submit(&registry, &state, invalid)
                .await
                .err()
                .unwrap_or_else(|| panic!("{kind} span {start}..{end} is accepted"));
            assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);
            assert!(err.message.contains(kind), "{}", err.message);
            assert_eq!(encode_snapshot(&index.read().unwrap()), before);
        }
    }

    let indexed = submit(&registry, &state, chunk.clone()).await.unwrap();
    assert_eq!(indexed.indexed_documents, 1);
    let dir = std::env::temp_dir().join(format!("turboembed-entry-span-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let outcome = persist_index_to_dir(&index.read().unwrap(), &dir, "entries.snap")
        .and_then(|_| load_index_from_dir(&dir, "entries.snap", None, true));
    std::fs::remove_dir_all(&dir).unwrap();
    let loaded = outcome.unwrap();
    assert_eq!(loaded.chunks[0].sparse_terms, chunk.sparse_terms);
    assert_eq!(loaded.chunks[0].token_vectors, chunk.token_vectors);
}
