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
    d.add(&Key::DEFAULT, chunk_rows(view, rows), by).unwrap();
}

fn chunk_rows(view: ViewId, rows: &[(u32, u32)]) -> Chunks {
    let n = rows.len();
    Chunks {
        spans: spans(view, rows),
        level: vec![0; n],
        parent: vec![None; n],
        sentences: (0..n as u32).map(|i| IxRange::new(i, i + 1)).collect(),
        cut: vec![Cut::Sentence; n],
        cost: vec![0; n],
        model_tokens: vec![1; n],
        over_budget: vec![false; n],
        prompt_overhead: 0,
    }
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_row_sees_only_layout_boxes_in_its_view_span() {
    use crate::proto::search::{FilterClause, QueryNode, SearchRequest, query_node::Clause};
    use turbo_analysis_layers::LayoutBoxes;
    let (srv, mut client) = server_with_index("layout-views").await;
    for right_page in [false, true] {
        let (mut d, view) = derived("\u{fb01}le", |b| b.replace(3, "fi"));
        let by = Provenance::by("test");
        d.add(&Key::DEFAULT, Sentences { spans: spans(view, &[(0, 1), (1, 4)]) }, by.clone()).unwrap();
        let mut layout = LayoutBoxes::new(view);
        layout.push(Span::new(0, 1), 1, 0., 0., 10., 10.);
        if right_page {
            layout.push(Span::new(1, 4), 2, 0., 0., 10., 10.);
        }
        d.add(&Key::DEFAULT, layout, by).unwrap();
        let id = if right_page { "both" } else { "left-only" };
        let req = crate::proto::search::IndexDocumentRequest { graph: graph(&d), ..doc("layout-views", id, "") };
        send(&mut client, vec![req]).await.unwrap();
        let filter = FilterClause { doc_id: id.into(), ..Default::default() };
        let hits = client
            .search(SearchRequest {
                index_name: "layout-views".into(),
                top_k: 2,
                query_ast: Some(QueryNode { clause: Some(Clause::Filter(filter)) }),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner()
            .hits;
        let mut rows: Vec<_> = hits
            .into_iter()
            .map(|hit| (hit.chunk_id, hit.page_boxes.into_iter().map(|b| b.page).collect::<Vec<_>>()))
            .collect();
        rows.sort();
        assert_eq!(
            rows,
            [(format!("{id}#S0"), vec![1]), (format!("{id}#S1"), if right_page { vec![2] } else { vec![] })]
        );
    }
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn token_vectors_use_their_named_subword_instance() {
    let (mut d, view) = derived("  Left Right", |b| b.replace(2, ""));
    let by = Provenance::by("test");
    d.add(&Key::DEFAULT, Sentences { spans: spans(view, &[(0, 4), (5, 10)]) }, by.clone()).unwrap();
    let named = Key::<Subwords>::named("right");
    for (key, v, row) in [(Key::DEFAULT, ViewId::SOURCE, (2, 6)), (named, view, (5, 10))] {
        d.add(&key, Subwords { spans: spans(v, &[row]), ids: vec![1], model: model(), token: None }, by.clone())
            .unwrap();
    }
    let vector = Vectors::<Subwords>::new(8, vec![1., 0., 0., 0., 0., 0., 0., 0.], vec![], model());
    d.add(&Key::DEFAULT, vector, Provenance { reads: vec![named.id()], ..by }).unwrap();
    assert_eq!(token_spans(&d, "named-sub").await, [vec![], vec![(7, 12)]]);
}

#[test]
fn chunk_features_must_share_a_chunk_instance() {
    let (mut d, view) = derived("  Left Right", |b| b.replace(2, ""));
    let by = Provenance::by("test");
    d.add(&Key::DEFAULT, Sentences { spans: spans(ViewId::SOURCE, &[(2, 6), (7, 12)]) }, by.clone()).unwrap();
    d.add(&Key::DEFAULT, chunk_rows(ViewId::SOURCE, &[(2, 6)]), by.clone()).unwrap();
    let named = Key::<Chunks>::named("right");
    let mut right = chunk_rows(view, &[(5, 10)]);
    right.sentences[0] = IxRange::new(1, 2);
    d.add(&named, right, by.clone()).unwrap();
    let provenance = Provenance { reads: vec![named.id()], ..by.clone() };
    let sparse = SparseTerms::<Chunks> {
        row: vec![0, 1],
        term: vec![7],
        weight: vec![1.],
        span: vec![Some(Span::new(5, 10))],
        occ: vec![],
        occ_at: vec![],
        model: model(),
        _of: PhantomData,
    };
    d.add(&Key::DEFAULT, sparse, provenance.clone()).unwrap();
    let row = extract_chunks_from_doc(&d, "d", 64).unwrap().remove(0);
    assert_eq!((row.span_start, row.span_end), (7, 12));
    assert_eq!((row.sparse_terms[0].span_start, row.sparse_terms[0].span_end), (7, 12));
    let vector = Vectors::<Chunks>::new(1, vec![1.], vec![], model());
    d.add(&Key::DEFAULT, vector, Provenance { reads: vec![Key::<Chunks>::DEFAULT.id()], ..by }).unwrap();
    let error = extract_chunks_from_doc(&d, "d", 64).unwrap_err();
    assert_eq!(error.code, turbo::status::INVALID_ARGUMENT);
    assert!(error.message.contains("different chunk layers"));
}
