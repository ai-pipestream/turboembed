//! IndexDocuments stores source-byte spans even when its annotations use a derived view.

use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, View, ViewBuilder};
use turbo_analysis_layers::{Block, Chunks, Cut, Levels, Sentences, Structure, Unit};

use crate::proto::search::{ChunkInput, IndexDocumentRequest};
use crate::search::retry_tests::{doc, send, server_with_index};

const SOURCE: &str = "  Go. North.";

#[derive(Clone, Copy, Debug)]
enum Rows {
    Sentences,
    Chunks,
    Levels,
}

fn annotated(rows: Rows, trimmed: bool) -> Vec<u8> {
    let mut d = Document::new(SOURCE);
    let source = d.get::<View>().unwrap().clone();
    let (view, start) = if trimmed {
        let mut b = ViewBuilder::new(source.text());
        b.replace(2, "");
        let (text, alignment) = b.finish();
        let key = Key::named("trimmed");
        d.add(&key, View::derived(&source, text, alignment), Provenance::by("trim")).unwrap();
        (d.get_key(&key).unwrap().id(), 4)
    } else {
        (source.id(), 6)
    };
    let north = Span::new(start, start + 6);
    let mut sentence_spans = Spans::new(view);
    sentence_spans.push(north);
    let by = Provenance::by("test");
    d.add(&Key::DEFAULT, Sentences { spans: sentence_spans }, by.clone()).unwrap();
    if matches!(rows, Rows::Chunks | Rows::Levels) {
        let mut spans = Spans::new(view);
        spans.push(north);
        d.add(
            &Key::DEFAULT,
            Chunks {
                spans,
                level: vec![0],
                parent: vec![None],
                sentences: vec![IxRange::new(0, 1)],
                cut: vec![Cut::Sentence],
                cost: vec![0],
                model_tokens: vec![2],
                over_budget: vec![false],
                prompt_overhead: 0,
            },
            by.clone(),
        )
        .unwrap();
    }
    if matches!(rows, Rows::Levels) {
        let mut sections = Spans::new(view);
        sections.push(north);
        d.add(
            &Key::DEFAULT,
            Structure { spans: sections, kind: vec![Block::Section], parent: vec![None], depth: vec![1] },
            by.clone(),
        )
        .unwrap();
        let mut spans = Spans::new(view);
        spans.push(Span::new(0, north.end));
        spans.push(north);
        spans.push(north);
        d.add(
            &Key::DEFAULT,
            Levels {
                spans,
                unit: vec![Unit::Document, Unit::Section(Ix::new(0)), Unit::Chunk(Ix::new(0))],
                parent: vec![None, Some(Ix::new(0)), Some(Ix::new(1))],
            },
            by,
        )
        .unwrap();
    }
    turbo_analysis::export::export(&d, crate::results::document::codecs()).unwrap().to_bytes().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_chunks_use_source_offsets() {
    let (srv, mut client) = server_with_index("projection").await;
    for rows in [Rows::Sentences, Rows::Chunks, Rows::Levels] {
        for trimmed in [false, true] {
            let graph = annotated(rows, trimmed);
            for supplied in ["", SOURCE] {
                let id = format!("{rows:?}-{trimmed}-{}", supplied.len());
                let req = IndexDocumentRequest { graph: graph.clone(), ..doc("projection", &id, supplied) };
                let indexed = send(&mut client, vec![req]).await.unwrap();
                let (suffix, count) = match rows {
                    Rows::Sentences => ("S0", 1),
                    Rows::Chunks => ("C0", 1),
                    Rows::Levels => ("L2", 3),
                };
                assert_eq!((indexed.indexed_documents, indexed.indexed_chunks), (1, count), "{id}");
                let chunk_id = format!("{id}#{suffix}");
                let (_, ix) = srv.search_registry.resolve_index("projection").unwrap();
                let ix = ix.read().unwrap();
                let stored = ix.chunks.iter().find(|c| c.chunk_id == chunk_id).unwrap();
                assert_eq!((stored.span, stored.text.as_str()), (Span::new(6, 12), "North."), "{id}");
                let parent_start = if matches!(rows, Rows::Levels) { 6 } else { 0 };
                assert_eq!(stored.parent_span, Some(Span::new(parent_start, 12)), "{id}");
                assert_eq!(stored.parent_text, &SOURCE[parent_start as usize..], "{id}");
            }
        }
    }
    // An explicit chunk is already in source coordinates, even beside a derived layer.
    let req = IndexDocumentRequest {
        graph: annotated(Rows::Sentences, true),
        chunks: vec![ChunkInput { span_start: 2, span_end: 5, ..Default::default() }],
        ..doc("projection", "explicit", SOURCE)
    };
    send(&mut client, vec![req]).await.unwrap();
    {
        let (_, ix) = srv.search_registry.resolve_index("projection").unwrap();
        let ix = ix.read().unwrap();
        let stored = ix.chunks.iter().find(|c| c.doc_id == "explicit").unwrap();
        assert_eq!((stored.span, stored.text.as_str()), (Span::new(2, 5), "Go."));
    }
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_derived_row_with_no_source_text_is_refused() {
    // A normalized list adds numbering. Its first row has no bytes in the original.
    let mut d = Document::new("North.");
    let source = d.get::<View>().unwrap().clone();
    let mut b = ViewBuilder::new(source.text());
    b.replace(0, "1. ");
    let (text, alignment) = b.finish();
    let key = Key::named("numbered");
    d.add(&key, View::derived(&source, text, alignment), Provenance::by("number")).unwrap();
    let mut spans = Spans::new(d.get_key(&key).unwrap().id());
    spans.push(Span::new(0, 2));
    spans.push(Span::new(3, 9));
    d.add(&Key::DEFAULT, Sentences { spans }, Provenance::by("test")).unwrap();
    let graph = turbo_analysis::export::export(&d, crate::results::document::codecs()).unwrap().to_bytes().unwrap();
    let (srv, mut client) = server_with_index("numbered").await;
    let req = IndexDocumentRequest { graph, ..doc("numbered", "item", "") };
    let error = send(&mut client, vec![req]).await.unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
    assert!(error.message().contains("has no text in the source view"));
    srv.stop().await;
}
