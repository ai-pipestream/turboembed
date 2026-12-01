//! Chunks taken from a graph layer on a derived view (here, the source with
//! its leading spaces trimmed) are sliced out of the source text at the
//! source offsets the view maps to, not at the view's own offsets.

use turbo_analysis::{Document, Key, Provenance, Span, Spans, View, ViewBuilder};
use turbo_analysis_layers::Sentences;

use crate::proto::search::*;
use crate::search::retry_tests::{doc, send, server_with_index};

const SOURCE: &str = "  Go. North.";

/// `SOURCE` as a graph whose sentences lie on a trimmed view.
fn trimmed_graph() -> Vec<u8> {
    let mut d = Document::new(SOURCE);
    let source = d.get::<View>().unwrap().clone();
    let mut b = ViewBuilder::new(source.text());
    b.replace(2, "");
    let (text, alignment) = b.finish();
    assert_eq!(text, "Go. North.");
    let by = Provenance::by("test");
    d.add(&Key::<View>::named("trimmed"), View::derived(&source, text, alignment), by.clone()).unwrap();
    let view = d.get_key(&Key::<View>::named("trimmed")).unwrap().id();
    let mut spans = Spans::new(view);
    spans.push(Span::new(0, 3));
    spans.push(Span::new(4, 10));
    d.add(&Key::DEFAULT, Sentences { spans }, by).unwrap();
    turbo_analysis::export::export(&d, crate::results::document::codecs()).unwrap().to_bytes().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chunks_from_a_derived_view_slice_the_source_where_the_view_maps() {
    let (srv, mut client) = server_with_index("v").await;
    let alone = IndexDocumentRequest { graph: trimmed_graph(), ..doc("v", "alone", "") };
    let both = IndexDocumentRequest { graph: trimmed_graph(), ..doc("v", "both", SOURCE) };
    send(&mut client, vec![alone, both]).await.unwrap();
    let chunks: Vec<(String, (u32, u32), String)> = {
        let (_, ix) = srv.search_registry.resolve_index("v").unwrap();
        let ix = ix.read().unwrap();
        ix.chunks.iter().map(|c| (c.doc_id.clone(), (c.span.start, c.span.end), c.text.clone())).collect()
    };
    for id in ["alone", "both"] {
        let mine: Vec<_> = chunks.iter().filter(|c| c.0 == id).map(|c| (c.1, c.2.as_str())).collect();
        assert_eq!(mine, [((2, 5), "Go."), ((6, 12), "North.")], "{id}");
    }
    srv.stop().await;
}
