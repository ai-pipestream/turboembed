use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::proto::search::{ChunkInput, IndexDocumentRequest, SparseEntryProto, TokenVectorInput};
use crate::search::retry_tests::{doc, send, server_with_index};
use crate::search::snapshot::{decode_snapshot, encode_snapshot};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_entry_spans_must_be_inside_the_chunk_on_utf8_boundaries() {
    let (srv, mut client) = server_with_index("s").await;
    let source = "aéx!";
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
    send(&mut client, vec![IndexDocumentRequest { chunks: vec![chunk], ..doc("s", "d", source) }]).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("s").unwrap();
    let original = encode_snapshot(&ix.read().unwrap());
    let loaded = decode_snapshot(&original).unwrap();
    assert_eq!(loaded.chunks[0].sparse_terms, [term]);
    assert_eq!(loaded.chunks[0].token_vectors, [token]);

    for place in ["stored chunk", "raw chunk", "retained chunk"] {
        for (start, end) in [(3, 1), (0, 1), (3, 5), (2, 3), (1, 6)] {
            for kind in ["sparse term", "token vector"] {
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
                if kind == "sparse term" {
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
    srv.stop().await;
}
