//! Boundaries of `POST /v1/rerank` and `POST /v1/chunks` the other
//! route tests leave out: an empty body, a rerank batch over the call's
//! item limit, a body over the message limit, and a chunk document over
//! the call's graph cap. Each refusal is that call's own, or the same
//! limit the call is held to.

use serde_json::json;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, OffsetMode, RerankAndHighlightRequest, RerankCandidateInputProto,
};
use turbo_kserve::results::{MAX_GRAPH_BYTES, MAX_RERANK_ITEMS};

use crate::json_edge::guards::{refused_as, says};
use crate::json_edge::http::{JSON, call};
use crate::json_edge::kserve::*;
use crate::json_edge::{CHUNKS, RERANK, analysis, serve_edge, tiny_edge};

/// Posts `body` and holds the refusal to `want`, with `names` in the message.
async fn refuses(addr: std::net::SocketAddr, path: &str, body: &[u8], want: (u16, String, String), names: &str) {
    let reply = call(addr, "POST", path, &[JSON], Some(body)).await;
    assert_eq!(refused_as(&reply), want, "{path} {}", String::from_utf8_lossy(body));
    assert!(reply.error().2.contains(names), "{path}: {:?}", reply.error());
}

/// A body with no JSON value, or a value that is not an object, is the
/// reader's refusal. Nothing is inferred from it.
#[tokio::test]
async fn an_empty_body_is_refused() {
    let (s, _c, addr) = tiny_edge(1).await;
    let want = says(400, "invalid_request_error", "INVALID_ARGUMENT");
    for path in [RERANK, CHUNKS] {
        for body in [b"".as_slice(), b" \n\t".as_slice(), b"null".as_slice(), b"[]".as_slice()] {
            refuses(addr, path, body, want.clone(), "expected an object").await;
        }
    }
    s.stop().await;
}

/// One more candidate than `MAX_RERANK_ITEMS` is the call's
/// `TURBO_E_CAPACITY`. The route does not cut the batch down to fit.
#[tokio::test]
async fn a_rerank_batch_over_the_item_limit_is_the_calls_refusal() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut c = analysis(&s).await.max_encoding_message_size(MAX);
    let n = MAX_RERANK_ITEMS as usize + 1;
    let one = RerankCandidateInputProto { text: "a".into(), ..Default::default() };
    let grpc = c
        .rerank_and_highlight(RerankAndHighlightRequest {
            query: "q".into(),
            rerank_model: "m".into(),
            candidates: vec![one; n],
            ..Default::default()
        })
        .await
        .expect_err("a batch over the item limit was served");
    assert_eq!(grpc.code(), Code::OutOfRange, "{grpc:?}");
    assert!(grpc.message().contains("max_rerank_items"), "{grpc:?}");

    let mut body = String::from(r#"{"model":"m","query":"q","documents":["#);
    for i in 0..n {
        if i > 0 {
            body.push(',');
        }
        body.push_str(r#""a""#);
    }
    body.push_str("]}");
    let reply = call(addr, "POST", RERANK, &[JSON], Some(body.as_bytes())).await;
    assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "TURBO_E_CAPACITY"));
    assert_eq!(reply.error().2, grpc.message());
    s.stop().await;
}

/// The body limit is the call's message limit on these routes too: a
/// document that pushes the body over it is `RESOURCE_EXHAUSTED` as a 413.
#[tokio::test]
async fn a_body_over_the_message_limit_is_refused_on_both_routes() {
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], 4096, Serve::default()).await;
    let mut c = analysis(&s).await;
    let big = "a ".repeat(4096);

    let grpc = c
        .rerank_and_highlight(RerankAndHighlightRequest {
            query: "q".into(),
            rerank_model: "m".into(),
            candidates: vec![RerankCandidateInputProto { text: big.clone(), ..Default::default() }],
            ..Default::default()
        })
        .await
        .expect_err("an oversized rerank message was served");
    assert_eq!(grpc.code(), Code::ResourceExhausted, "{grpc:?}");
    let rerank = json!({ "model": "m", "query": "q", "documents": [big.clone()] }).to_string();
    refuses(addr, RERANK, rerank.as_bytes(), says(413, "invalid_request_error", "RESOURCE_EXHAUSTED"), "4096 bytes")
        .await;

    let grpc = c
        .analyze_document_progressive(AnalyzePipelineRequest {
            text: big.clone(),
            model: NAME.into(),
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        })
        .await
        .expect_err("an oversized chunks message was served");
    assert_eq!(grpc.code(), Code::ResourceExhausted, "{grpc:?}");
    let chunks = json!({ "model": NAME, "text": big }).to_string();
    refuses(addr, CHUNKS, chunks.as_bytes(), says(413, "invalid_request_error", "RESOURCE_EXHAUSTED"), "4096 bytes")
        .await;
    s.stop().await;
}

/// A document one byte over `max_graph_bytes` is the call's
/// `TURBO_E_CAPACITY`, named as that limit. The route does not cut it.
#[tokio::test]
async fn a_chunk_document_over_the_graph_cap_is_the_calls_refusal() {
    let limit = (MAX_GRAPH_BYTES as usize) + (1 << 20);
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], limit, Serve::default()).await;
    let mut c = analysis(&s).await.max_encoding_message_size(limit).max_decoding_message_size(limit);
    let text = "a".repeat(MAX_GRAPH_BYTES as usize + 1);
    let grpc = c
        .analyze_document_progressive(AnalyzePipelineRequest {
            text: text.clone(),
            model: NAME.into(),
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        })
        .await
        .expect_err("a document over the graph cap was served");
    assert_eq!(refusal(&grpc), (Code::OutOfRange, turbo_kserve::api::TURBO_E_CAPACITY, 0), "{grpc:?}");
    assert!(grpc.message().contains("max_graph_bytes"), "{grpc:?}");
    let body = json!({ "model": NAME, "text": text }).to_string();
    let reply = call(addr, "POST", CHUNKS, &[JSON], Some(body.as_bytes())).await;
    assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "TURBO_E_CAPACITY"));
    assert_eq!(reply.error().2, grpc.message());
    s.stop().await;
}
