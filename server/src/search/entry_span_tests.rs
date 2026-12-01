//! The spans a chunk's sparse terms and token vectors carry are checked as
//! the chunk span is: in the text, in order, on character boundaries, and
//! inside their chunk. `Search` returns them for a client to slice with.

use tonic::Code;

use crate::proto::search::*;
use crate::search::retry_tests::{doc, send, server_with_index};

const TEXT: &str = "héllo wörld";

fn sparse(start: u32, end: u32) -> SparseEntryProto {
    SparseEntryProto { term_id: 7, weight: 1.0, span_start: start, span_end: end, has_span: true, ..Default::default() }
}

fn token(start: u32, end: u32) -> TokenVectorInput {
    let mut values = vec![0.0; 8];
    values[0] = 1.0;
    TokenVectorInput { values, span_start: start, span_end: end, has_span: true }
}

/// A document of `TEXT` with one chunk over `chunk`, carrying the entries.
fn with_chunk(
    id: &str,
    chunk: (u32, u32),
    sparse_terms: Vec<SparseEntryProto>,
    token_vectors: Vec<TokenVectorInput>,
) -> IndexDocumentRequest {
    let c = ChunkInput { span_start: chunk.0, span_end: chunk.1, sparse_terms, token_vectors, ..Default::default() };
    IndexDocumentRequest { chunks: vec![c], ..doc("s", id, TEXT) }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_entry_span_outside_the_text_or_its_chunk_is_refused() {
    let (srv, mut client) = server_with_index("s").await;
    let len = TEXT.len() as u32;
    let world = TEXT.find("wörld").unwrap() as u32;
    // Each bad span, first as a sparse term and then as a token vector,
    // behind a good entry so a check may not stop at the first one.
    let bad = [
        ((0, len), (5, 3), "inverted, both ends on the text"),
        ((0, len), (2, 3), "inside the two-byte `é`"),
        ((0, len), (4_000_000_000, 4_000_000_001), "past the end"),
        ((0, len), (5, len + 1), "one byte past the end"),
        ((world, len), (0, 5), "before its chunk"),
        ((0, 6), (world, len), "after its chunk"),
    ];
    for (i, (chunk, (start, end), what)) in bad.into_iter().enumerate() {
        let good = (chunk.0, chunk.0 + 1);
        for (kind, req) in [
            (
                "sparse_term 1",
                with_chunk(&format!("s{i}"), chunk, vec![sparse(good.0, good.1), sparse(start, end)], vec![]),
            ),
            (
                "token_vector 1",
                with_chunk(&format!("t{i}"), chunk, vec![], vec![token(good.0, good.1), token(start, end)]),
            ),
        ] {
            let err = send(&mut client, vec![req]).await.unwrap_err();
            assert_eq!(err.code(), Code::InvalidArgument, "{what} ({kind}): {err:?}");
            assert!(err.message().contains(&format!("chunk 0 {kind} span")), "{what}: {}", err.message());
        }
    }
    assert!(srv.search_registry.resolve_index("s").unwrap().1.read().unwrap().docs.is_empty());

    // Spans on the text and inside the chunk, including empty ones and the
    // chunk's own ends, are kept; an entry without a span is not checked.
    let unset = SparseEntryProto { span_start: 900, span_end: 5, has_span: false, ..sparse(0, 0) };
    let ok =
        with_chunk("ok", (0, len), vec![sparse(0, 1), sparse(1, 3), unset], vec![token(world, len), token(len, len)]);
    send(&mut client, vec![ok]).await.unwrap();
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn maxsim_cites_the_source_span_of_a_token_in_a_derived_view() {
    use turbo_analysis::{Document, Key, ModelRef, Provenance, Span, Spans, View, ViewBuilder, ViewId};
    use turbo_analysis_layers::{Sentences, Subwords, Vectors};

    let source = "éx";
    let mut graph = Document::new(source);
    let parent = graph.get::<View>().unwrap().clone();
    let mut builder = ViewBuilder::new(source);
    builder.replace(2, "e");
    let (text, alignment) = builder.finish();
    let key = Key::<View>::named("normalized");
    let by = Provenance::by("test");
    graph.add(&key, View::derived(&parent, text, alignment), by.clone()).unwrap();
    let mut sentences = Spans::new(ViewId::SOURCE);
    sentences.push(Span::new(0, 3));
    graph.add(&Key::DEFAULT, Sentences { spans: sentences }, by.clone()).unwrap();
    let mut spans = Spans::new(graph.get_key(&key).unwrap().id());
    spans.push(Span::new(0, 1));
    let model = ModelRef { id: "test".into(), revision: "test".into(), sha256: "test".into() };
    graph.add(&Key::DEFAULT, Subwords { spans, ids: vec![1], model: model.clone(), token: None }, by.clone()).unwrap();
    let values = token(0, 1).values;
    graph.add(&Key::DEFAULT, Vectors::<Subwords>::new(8, values.clone(), vec![], model), by).unwrap();
    let graph = turbo_analysis::export::export(&graph, crate::results::document::codecs()).unwrap().to_bytes().unwrap();

    let (srv, mut client) = server_with_index("s").await;
    send(&mut client, vec![IndexDocumentRequest { graph, ..doc("s", "derived", "") }]).await.unwrap();
    let response = client
        .search(SearchRequest {
            index_name: "s".into(),
            query_ast: Some(QueryNode {
                clause: Some(query_node::Clause::LateInteraction(LateInteractionClause {
                    query_space: super::retry_tests::spec("s", 64).space,
                    query_token_vectors: values,
                    top_k: 1,
                })),
            }),
            top_k: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(response.hits.len(), 1);
    let matched = &response.hits[0].attribution.as_ref().unwrap().matched_spans[0];
    assert_eq!(matched.source, "maxsim");
    let span = matched.span.as_ref().unwrap();
    assert_eq!((span.start, span.end), (0, 2));
    assert_eq!(&source[span.start as usize..span.end as usize], "é");
    srv.stop().await;
}
