//! A snapshot that holds a float no index accepts is refused on load.

use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::proto::search::*;
use crate::search::registry::HybridIndex;
use crate::search::retry_tests::{TEXT, doc, send, server_with_index};
use crate::search::snapshot::{decode_snapshot, encode_snapshot};

/// Puts `bad` into one float of `ix`, chosen by `place`.
fn poison(ix: &mut HybridIndex, place: usize, bad: f32) {
    let tokens = TokenVectorInput { values: vec![0.5, bad], ..Default::default() };
    let page_box = PageBoundingBoxProto { page: 1, x0: 0.0, y0: 0.0, x1: bad, y1: 1.0 };
    let doc = &mut ix.docs[0];
    match place {
        0 => ix.chunks[0].sparse_terms[0].weight = bad,
        1 => ix.chunks[0].dense_vector = Some(vec![bad; 8]),
        2 => ix.chunks[0].token_vectors.push(tokens),
        3 => doc.raw_chunks[0].sparse_terms[0].weight = bad,
        4 => doc.raw_chunks[0].dense_vector = vec![bad; 8],
        5 => doc.raw_chunks[0].token_vectors.push(tokens),
        6 => doc.raw_chunks[0].page_boxes.push(page_box),
        7 => doc.chunks[0].sparse_terms[0].weight = bad,
        8 => doc.chunks[0].dense_vector = vec![bad; 8],
        9 => doc.chunks[0].token_vectors.push(tokens),
        10 => doc.chunks[0].page_boxes.push(page_box),
        _ => doc.layout_boxes.push(LayoutBoxInput { page: 1, x0: bad, ..Default::default() }),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_holding_a_non_finite_value_is_refused() {
    let (srv, mut client) = server_with_index("finite").await;
    let term = SparseEntryProto { term_text: "alpha".into(), weight: 0.5, ..Default::default() };
    let chunk = ChunkInput { span_end: 5, sparse_terms: vec![term], ..Default::default() };
    send(&mut client, vec![IndexDocumentRequest { chunks: vec![chunk], ..doc("finite", "w1", TEXT) }]).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("finite").unwrap();
    let base = encode_snapshot(&ix.read().unwrap());
    srv.stop().await;
    // A snapshot carries floats in the stored chunks, in the chunks a
    // retained document was sent with, in the chunks prepared from them, and
    // in the document's layout boxes. Each place is corrupted on its own, so
    // each check must refuse it.
    for place in 0..12 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut ix = decode_snapshot(&base).expect("a finite snapshot loads");
            poison(&mut ix, place, bad);
            let err =
                decode_snapshot(&encode_snapshot(&ix)).err().unwrap_or_else(|| panic!("{bad} in {place} is refused"));
            assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "DATA_LOSS for {bad} in {place}");
            assert!(err.message.contains("non-finite"), "{}", err.message);
        }
    }
}
