use std::path::PathBuf;

use turbo_example_opensearch::{bulk_ndjson, hybrid_query, index_mapping, pipeline, project_documents, rerank_request};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{
    CapabilitiesRequest, ModelRef, OffsetMode, RerankAndHighlightResponse, RerankedCandidateProto,
    SemanticHighlightSpanProto,
};
use turbo_kserve::{Serve, Server};

fn bundle() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

#[tokio::test]
async fn opensearch_hybrid_projection_and_rerank_wire_smoke() {
    let analyzer = pipeline(&bundle()).unwrap();
    let docs = [
        ("doc-a", "TurboEmbed runs native embeddings and rerankers on CPU and GPU."),
        ("doc-b", "OpenSearch hybrid search merges BM25, sparse rank features and kNN vectors."),
    ];
    let projected = project_documents(&analyzer, &docs).unwrap();
    assert_eq!(projected.len(), 2);
    assert_eq!(projected[0].dense.len(), 32);
    assert!(!projected[0].sparse_terms.is_empty());

    let mapping = index_mapping(32);
    assert_eq!(mapping["mappings"]["properties"]["embedding"]["dimension"], 32);
    assert_eq!(mapping["mappings"]["properties"]["sparse_terms"]["type"], "rank_features");

    let ndjson = bulk_ndjson("docs", &projected);
    let lines: Vec<&str> = ndjson.lines().collect();
    assert_eq!(lines.len(), 4);
    for line in lines {
        let _: serde_json::Value = serde_json::from_str(line).unwrap();
    }

    let query = hybrid_query("native embeddings", &projected[0].dense, &projected[0].sparse_terms, 5);
    assert_eq!(query["query"]["hybrid"]["queries"].as_array().unwrap().len(), 3);

    let req = rerank_request("rerank", "tiny-bert", "native embeddings", &projected);
    assert_eq!(req.candidates.len(), 2);

    // Start an in-process turbo-kserve server and verify gRPC Capabilities +
    // RoundTripRerankAndHighlight over the wire.
    let model =
        ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle().display())).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let url = format!("http://{}", server.local_addr());
    let mut client = AnalysisServiceClient::connect(url).await.unwrap();
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.bundles.len(), 1);

    let response = RerankAndHighlightResponse {
        query: req.query.clone(),
        rerank_model: Some(ModelRef { id: "cross-encoder/demo".into(), revision: "1".into(), sha256: "a".repeat(64) }),
        highlight_model: None,
        offsets: OffsetMode::Utf8 as i32,
        results: vec![
            RerankedCandidateProto {
                input_index: 0,
                doc_id: "doc-a".into(),
                raw_logit: 2.5,
                calibrated_probability: 0.92,
                conformal_p_value: None,
                highlights: vec![SemanticHighlightSpanProto {
                    span_start: 0,
                    span_end: 10,
                    parent_span_start: 0,
                    parent_span_end: 10,
                    score: 0.95,
                    surface: "TurboEmbed".into(),
                }],
                qa_abstained: false,
                qa_null_probability: None,
            },
            RerankedCandidateProto {
                input_index: 1,
                doc_id: "doc-b".into(),
                raw_logit: 0.4,
                calibrated_probability: 0.60,
                conformal_p_value: None,
                highlights: Vec::new(),
                qa_abstained: false,
                qa_null_probability: None,
            },
        ],
    };
    let echoed = client.round_trip_rerank_and_highlight(response.clone()).await.unwrap().into_inner();
    assert_eq!(echoed.results.len(), 2);
    assert_eq!(echoed.results[0].doc_id, "doc-a");
    server.stop().await;
}
