//! The light build (docs/kserve-lite.md) serves neither call that the
//! rerank and chunks routes make. Each route answers what its call
//! answers there, UNIMPLEMENTED as a 501 naming the build, and is counted
//! as that call; the embeddings and model routes answer as in any build.

use serde_json::json;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, RerankAndHighlightRequest};

use crate::json_edge::guards::{counted, refused_as, says};
use crate::json_edge::http::{get, post};
use crate::json_edge::kserve::*;
use crate::json_edge::{CHUNKS, EMBEDDINGS, MODELS, RERANK, analysis, tiny_edge};

#[tokio::test]
async fn the_rerank_and_chunks_routes_answer_their_calls_unimplemented() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut grpc = analysis(&s).await;
    let rerank = grpc.rerank_and_highlight(RerankAndHighlightRequest::default()).await.unwrap_err();
    let chunks = grpc.analyze_document_progressive(AnalyzePipelineRequest::default()).await.unwrap_err();
    for (path, body, call, status) in [
        (RERANK, json!({ "model": NAME, "query": "q", "documents": ["a"] }), "RerankAndHighlight", rerank),
        (CHUNKS, json!({ "model": NAME, "text": "One sentence." }), "AnalyzeDocumentProgressive", chunks),
    ] {
        assert_eq!(status.code(), tonic::Code::Unimplemented, "{call}: {status:?}");
        let said = format!("{call} is not served by the kserve-lite build; it needs the full turbo-kserve");
        assert_eq!(status.message(), said);
        let reply = post(addr, path, &body).await;
        assert_eq!(refused_as(&reply), says(501, "server_error", "UNIMPLEMENTED"), "{path}");
        assert_eq!(reply.error().2, said, "{path}: the route's message is the call's");
        let method = format!("turbo.result.v1.AnalysisService/{call}");
        assert_eq!(counted(&s, &method, "UNIMPLEMENTED"), 2, "{call}: once over gRPC, once over JSON");
        assert_eq!(counted(&s, &method, "OK"), 0, "{call}");
    }
    let hello = json!({ "model": NAME, "input": "hello world" });
    assert_eq!(post(addr, EMBEDDINGS, &hello).await.status, 200);
    assert_eq!(get(addr, MODELS).await.json()["data"][0]["id"], NAME);
    s.stop().await;
}
