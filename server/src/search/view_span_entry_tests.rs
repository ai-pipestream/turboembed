//! Entry spans (sparse terms and token vectors) of chunks on a derived view
//! are source spans inside their own chunk, also where an edit is cut.

use std::marker::PhantomData;

use turbo_analysis::{Document, IxRange, Key, ModelRef, Provenance, Span, ViewId};
use turbo_analysis_layers::{Chunks, Cut, Sentences, SparseTerms, Subwords, Vectors};

use crate::search::retry_tests::{doc, send, server_with_index};
use crate::search::segment::extract_chunks_from_doc;
use crate::search::view_span_tests::{derived, graph, spans, stored, trimmed};

fn model() -> ModelRef {
    ModelRef { id: "org/m".into(), revision: "r1".into(), sha256: "abc".into() }
}

/// One chunk per sentence, both at `rows` of `view`.
fn chunks(d: &mut Document, view: ViewId, rows: &[(u32, u32)]) {
    let by = Provenance::by("test");
    d.add(&Key::DEFAULT, Sentences { spans: spans(view, rows) }, by.clone()).unwrap();
    let n = rows.len();
    let c = Chunks {
        spans: spans(view, rows),
        level: vec![0; n],
        parent: vec![None; n],
        sentences: (0..n as u32).map(|i| IxRange::new(i, i + 1)).collect(),
        cut: vec![Cut::Sentence; n],
        cost: vec![0; n],
        model_tokens: vec![1; n],
        over_budget: vec![false; n],
        prompt_overhead: 0,
    };
    d.add(&Key::DEFAULT, c, by).unwrap();
}

/// Subwords at `rows` of `view`, each with a unit vector of width 8.
fn subwords(d: &mut Document, view: ViewId, rows: &[(u32, u32)]) {
    let by = Provenance::by("test");
    let n = rows.len();
    let s = Subwords { spans: spans(view, rows), ids: vec![1; n], model: model(), token: None };
    d.add(&Key::DEFAULT, s, by.clone()).unwrap();
    let mut data = vec![0.0f32; n * 8];
    for row in 0..n {
        data[row * 8 + row % 8] = 1.0;
    }
    d.add(&Key::DEFAULT, Vectors::<Subwords>::new(8, data, Vec::new(), model()), by).unwrap();
}

/// The token spans of each chunk of `d`, indexed alone.
async fn token_spans(d: &Document, index: &str) -> Vec<Vec<(u32, u32)>> {
    let (srv, mut client) = server_with_index(index).await;
    send(&mut client, vec![crate::proto::search::IndexDocumentRequest { graph: graph(d), ..doc(index, "d", "") }])
        .await
        .unwrap();
    let out = stored(&srv, index, "d").into_iter().map(|r| r.4).collect();
    srv.stop().await;
    out
}

/// `SparseTerms<Chunks>` entry spans are offsets into the chunks' trimmed
/// view, and come out at their source spans. The graph wire format has no
/// codec for this layer, so the document goes to the extractor directly.
#[test]
fn sparse_entry_spans_on_a_derived_view_are_source_spans() {
    let (mut d, view) = trimmed();
    chunks(&mut d, view, &[(0, 3), (4, 10)]);
    let sparse = SparseTerms::<Chunks> {
        row: vec![0, 1, 2],
        term: vec![7, 9],
        weight: vec![1.0, 2.0],
        span: vec![Some(Span::new(0, 2)), Some(Span::new(4, 9))],
        occ: Vec::new(),
        occ_at: Vec::new(),
        model: model(),
        _of: PhantomData,
    };
    d.add(&Key::DEFAULT, sparse, Provenance::by("test")).unwrap();
    let out = extract_chunks_from_doc(&d, "d", 0).unwrap();
    let got: Vec<_> = out
        .iter()
        .flat_map(|c| c.sparse_terms.iter().map(|e| (e.term_id, e.has_span, e.span_start, e.span_end)))
        .collect();
    assert_eq!(got, [(7, true, 2, 4), (9, true, 6, 11)]);
}

/// NFKC turns the ligature `ﬁ` (3 bytes) into `fi`. A chunk `f` that ends
/// inside that edit keeps only its own subword: the row goes straight to
/// the subword view, not out to the source and back, which would widen it
/// to `fi`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chunk_cut_inside_an_edit_keeps_only_its_own_subwords() {
    let (mut d, view) = derived("\u{FB01}le", |b| b.replace(3, "fi"));
    assert_eq!(d.text(view), "file");
    chunks(&mut d, view, &[(0, 1), (1, 4)]);
    subwords(&mut d, view, &[(0, 1), (1, 2), (2, 4)]);
    assert_eq!(token_spans(&d, "nfkc").await, [vec![(0, 3)], vec![(0, 3), (3, 5)]]);
}

/// A subword view that folds `ab` into `X`: the subword maps to source
/// 0..2, wider than either chunk, so each chunk cites it inside itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_subword_wider_than_its_chunk_is_cited_inside_the_chunk() {
    let (mut d, view) = derived("ab", |b| b.replace(2, "X"));
    assert_eq!(d.text(view), "X");
    chunks(&mut d, ViewId::SOURCE, &[(0, 1), (1, 2)]);
    subwords(&mut d, view, &[(0, 1)]);
    assert_eq!(token_spans(&d, "fold").await, [vec![(0, 1)], vec![(1, 2)]]);
}
