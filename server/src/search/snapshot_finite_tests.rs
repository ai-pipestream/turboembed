//! A snapshot that holds a float no index accepts is refused on load.

use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::proto::search::*;
use crate::search::registry::HybridIndex;
use crate::search::retry_tests::{TEXT, doc, send, server_with_index};
use crate::search::snapshot::{decode_snapshot, encode_snapshot};

/// Puts `bad` into one float of `ix`, chosen by `place`. With `second`,
/// the value sits behind a finite one in every list it travels through:
/// the second chunk, the second element, term, vector, or box.
fn poison(ix: &mut HybridIndex, place: usize, bad: f32, second: bool) {
    let at = usize::from(second);
    let tokens = TokenVectorInput { values: vec![0.5, bad], ..Default::default() };
    let finite_tokens = TokenVectorInput { values: vec![0.5], ..Default::default() };
    let page_box = PageBoundingBoxProto { page: 1, x0: 0.0, y0: 0.0, x1: bad, y1: 1.0 };
    let finite_box = PageBoundingBoxProto { page: 1, x0: 0.0, y0: 0.0, x1: 1.0, y1: 1.0 };
    let dense = |second: bool| {
        if second {
            let mut v = vec![0.5; 8];
            v[1] = bad;
            v
        } else {
            vec![bad; 8]
        }
    };
    fn weight(terms: &mut Vec<SparseEntryProto>, bad: f32, second: bool) {
        if second {
            terms.push(SparseEntryProto { term_text: "beta".into(), weight: bad, ..Default::default() });
        } else {
            terms[0].weight = bad;
        }
    }
    fn vectors(list: &mut Vec<TokenVectorInput>, finite: TokenVectorInput, bad: TokenVectorInput, second: bool) {
        if second {
            list.push(finite);
        }
        list.push(bad);
    }
    fn boxes(
        list: &mut Vec<PageBoundingBoxProto>,
        finite: PageBoundingBoxProto,
        bad: PageBoundingBoxProto,
        second: bool,
    ) {
        if second {
            list.push(finite);
        }
        list.push(bad);
    }
    let doc = &mut ix.docs[0];
    match place {
        0 => weight(&mut ix.chunks[at].sparse_terms, bad, second),
        1 => ix.chunks[at].dense_vector = Some(dense(second)),
        2 => vectors(&mut ix.chunks[at].token_vectors, finite_tokens, tokens, second),
        3 => weight(&mut doc.raw_chunks[at].sparse_terms, bad, second),
        4 => doc.raw_chunks[at].dense_vector = dense(second),
        5 => vectors(&mut doc.raw_chunks[at].token_vectors, finite_tokens, tokens, second),
        6 => boxes(&mut doc.raw_chunks[at].page_boxes, finite_box, page_box, second),
        7 => weight(&mut doc.chunks[at].sparse_terms, bad, second),
        8 => doc.chunks[at].dense_vector = dense(second),
        9 => vectors(&mut doc.chunks[at].token_vectors, finite_tokens, tokens, second),
        10 => boxes(&mut doc.chunks[at].page_boxes, finite_box, page_box, second),
        _ => {
            if second {
                doc.layout_boxes.push(LayoutBoxInput { page: 1, ..Default::default() });
            }
            doc.layout_boxes.push(LayoutBoxInput { page: 1, x0: bad, ..Default::default() });
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_holding_a_non_finite_value_is_refused() {
    let (srv, mut client) = server_with_index("finite").await;
    let term = SparseEntryProto { term_text: "alpha".into(), weight: 0.5, ..Default::default() };
    let chunk = ChunkInput { span_end: 5, sparse_terms: vec![term.clone()], ..Default::default() };
    let second_chunk = ChunkInput { span_start: 6, span_end: 10, sparse_terms: vec![term], ..Default::default() };
    send(&mut client, vec![IndexDocumentRequest { chunks: vec![chunk, second_chunk], ..doc("finite", "w1", TEXT) }])
        .await
        .unwrap();
    let (_, ix) = srv.search_registry.resolve_index("finite").unwrap();
    let base = encode_snapshot(&ix.read().unwrap());
    srv.stop().await;
    // A snapshot carries floats in the stored chunks, in the chunks a
    // retained document was sent with, in the chunks prepared from them, and
    // in the document's layout boxes. Each place is corrupted on its own, so
    // each check must refuse it — in the first position of a list and behind
    // a finite neighbour, so a scan may not stop at the first float it sees.
    for place in 0..12 {
        for second in [false, true] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut ix = decode_snapshot(&base).expect("a finite snapshot loads");
                poison(&mut ix, place, bad, second);
                let err = decode_snapshot(&encode_snapshot(&ix))
                    .err()
                    .unwrap_or_else(|| panic!("{bad} in {place} (second={second}) is refused"));
                assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "DATA_LOSS for {bad} in {place} (second={second})");
                assert!(err.message.contains("non-finite"), "{}", err.message);
            }
        }
    }
}
