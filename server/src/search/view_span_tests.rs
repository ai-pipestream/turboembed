//! Chunks taken from a graph layer on a derived view (here, the source with
//! its leading spaces trimmed) are sliced out of the source text at the
//! source offsets the view maps to, not at the view's own offsets.

use turbo_analysis::{Document, Ix, IxRange, Key, Layer, ModelRef, Provenance, Span, Spans, View, ViewBuilder, ViewId};
use turbo_analysis_layers::{Block, Chunks, Cut, Levels, Sentences, Structure, Subwords, Unit, Vectors};

use crate::proto::search::*;
use crate::search::retry_tests::{doc, send, server_with_index};

const SOURCE: &str = "  Go. North.";

/// A document of `source` with a derived view `edit` makes of it, and that
/// view's id.
pub(super) fn derived(source: &str, edit: impl FnOnce(&mut ViewBuilder)) -> (Document, ViewId) {
    let mut d = Document::new(source);
    let src = d.get::<View>().unwrap().clone();
    let mut b = ViewBuilder::new(src.text());
    edit(&mut b);
    let (text, alignment) = b.finish();
    let key = Key::<View>::named("derived");
    d.add(&key, View::derived(&src, text, alignment), Provenance::by("test")).unwrap();
    let view = d.get_key(&key).unwrap().id();
    (d, view)
}

/// `SOURCE` with its two leading spaces trimmed: `"Go. North."`.
pub(super) fn trimmed() -> (Document, ViewId) {
    let (d, view) = derived(SOURCE, |b| b.replace(2, ""));
    assert_eq!(d.text(view), "Go. North.");
    (d, view)
}

pub(super) fn spans<L: Layer>(view: ViewId, of: &[(u32, u32)]) -> Spans<L> {
    let mut s = Spans::new(view);
    for &(a, b) in of {
        s.push(Span::new(a, b));
    }
    s
}

pub(super) fn graph(d: &Document) -> Vec<u8> {
    turbo_analysis::export::export(d, crate::results::document::codecs()).unwrap().to_bytes().unwrap()
}

/// `SOURCE` as a graph whose sentences lie on a trimmed view.
fn trimmed_graph() -> Vec<u8> {
    let (mut d, view) = trimmed();
    d.add(&Key::DEFAULT, Sentences { spans: spans(view, &[(0, 3), (4, 10)]) }, Provenance::by("test")).unwrap();
    graph(&d)
}

/// The stored chunks of `doc_id` in index `index`, as (span, text, parent
/// span, parent text, token spans).
pub(super) type Row = ((u32, u32), String, Option<(u32, u32)>, String, Vec<(u32, u32)>);
pub(super) fn stored(srv: &crate::Server, index: &str, doc_id: &str) -> Vec<Row> {
    let (_, ix) = srv.search_registry.resolve_index(index).unwrap();
    let ix = ix.read().unwrap();
    ix.chunks
        .iter()
        .filter(|c| c.doc_id == doc_id)
        .map(|c| {
            (
                (c.span.start, c.span.end),
                c.text.clone(),
                c.parent_span.map(|p| (p.start, p.end)),
                c.parent_text.clone(),
                c.token_vectors.iter().map(|t| (t.span_start, t.span_end)).collect(),
            )
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chunks_from_a_derived_view_slice_the_source_where_the_view_maps() {
    let (srv, mut client) = server_with_index("v").await;
    let alone = IndexDocumentRequest { graph: trimmed_graph(), ..doc("v", "alone", "") };
    let both = IndexDocumentRequest { graph: trimmed_graph(), ..doc("v", "both", SOURCE) };
    send(&mut client, vec![alone, both]).await.unwrap();
    for id in ["alone", "both"] {
        let mine: Vec<_> = stored(&srv, "v", id).into_iter().map(|r| (r.0, r.1)).collect();
        assert_eq!(mine, [((2, 5), "Go.".to_owned()), ((6, 12), "North.".to_owned())], "{id}");
    }
    srv.stop().await;
}

/// A `Levels` layer on the trimmed view: the chunk row and its section
/// parent both name `North.`, at 6..12 of the source.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_level_and_its_parent_on_a_derived_view_are_source_spans() {
    let (mut d, view) = trimmed();
    let by = Provenance::by("test");
    d.add(&Key::DEFAULT, Sentences { spans: spans(view, &[(4, 10)]) }, by.clone()).unwrap();
    let chunks = Chunks {
        spans: spans(view, &[(4, 10)]),
        level: vec![0],
        parent: vec![None],
        sentences: vec![IxRange::new(0, 1)],
        cut: vec![Cut::Sentence],
        cost: vec![0],
        model_tokens: vec![2],
        over_budget: vec![false],
        prompt_overhead: 0,
    };
    d.add(&Key::DEFAULT, chunks, by.clone()).unwrap();
    let structure =
        Structure { spans: spans(view, &[(4, 10)]), kind: vec![Block::Section], parent: vec![None], depth: vec![1] };
    d.add(&Key::DEFAULT, structure, by.clone()).unwrap();
    let levels = Levels {
        spans: spans(view, &[(0, 10), (4, 10), (4, 10)]),
        unit: vec![Unit::Document, Unit::Section(Ix::new(0)), Unit::Chunk(Ix::new(0))],
        parent: vec![None, Some(Ix::new(0)), Some(Ix::new(1))],
    };
    d.add(&Key::DEFAULT, levels, by).unwrap();
    let (srv, mut client) = server_with_index("lv").await;
    send(&mut client, vec![IndexDocumentRequest { graph: graph(&d), ..doc("lv", "d", "") }]).await.unwrap();
    let rows = stored(&srv, "lv", "d");
    assert_eq!(rows.len(), 3);
    let chunk = &rows[2];
    assert_eq!((chunk.0, chunk.1.as_str()), ((6, 12), "North."));
    assert_eq!((chunk.2, chunk.3.as_str()), (Some((6, 12)), "North."));
    srv.stop().await;
}

/// Subwords on the trimmed view: each chunk keeps the token vectors of its
/// own subwords, each at its source span.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn token_vectors_on_a_derived_view_are_source_spans() {
    let (mut d, view) = trimmed();
    let by = Provenance::by("test");
    d.add(&Key::DEFAULT, Sentences { spans: spans(view, &[(0, 3), (4, 10)]) }, by.clone()).unwrap();
    let model = ModelRef { id: "org/m".into(), revision: "r1".into(), sha256: "abc".into() };
    let subwords = Subwords {
        spans: spans(view, &[(0, 2), (2, 3), (4, 9), (9, 10)]),
        ids: vec![1, 2, 3, 2],
        model: model.clone(),
        token: None,
    };
    d.add(&Key::DEFAULT, subwords, by.clone()).unwrap();
    let mut data = vec![0.0f32; 4 * 8];
    for row in 0..4 {
        data[row * 8 + row] = 1.0;
    }
    d.add(&Key::DEFAULT, Vectors::<Subwords>::new(8, data, Vec::new(), model), by).unwrap();
    let (srv, mut client) = server_with_index("tv").await;
    send(&mut client, vec![IndexDocumentRequest { graph: graph(&d), ..doc("tv", "d", "") }]).await.unwrap();
    let tokens: Vec<_> = stored(&srv, "tv", "d").into_iter().map(|r| r.4).collect();
    assert_eq!(tokens, [vec![(2, 4), (4, 5)], vec![(6, 11), (11, 12)]]);
    srv.stop().await;
}

/// A normalizer that numbers a list adds `1. `: a sentence on those bytes
/// has no text in the source, and the request is refused rather than
/// indexing an empty chunk.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_derived_row_with_no_source_text_is_refused() {
    let (mut d, view) = derived("North.", |b| b.replace(0, "1. "));
    assert_eq!(d.text(view), "1. North.");
    d.add(&Key::DEFAULT, Sentences { spans: spans(view, &[(0, 2), (3, 9)]) }, Provenance::by("test")).unwrap();
    let (srv, mut client) = server_with_index("n").await;
    let err =
        send(&mut client, vec![IndexDocumentRequest { graph: graph(&d), ..doc("n", "d", "") }]).await.unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");
    assert!(err.message().contains("has no text in the source view"), "{}", err.message());
    assert!(stored(&srv, "n", "d").is_empty());
    srv.stop().await;
}
