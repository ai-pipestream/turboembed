use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo_example_opensearch::{
    OpenSearchPipeline, bulk_ndjson, hybrid_query, index_mapping, rerank_request, search_pipeline,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::proto::result::CapabilitiesRequest;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::{Serve, Server};
use turbo_scratch::Scratch;

fn testdata() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
}

/// Copies `tiny-bert-bundle` to a scratch directory and appends a deterministic
/// MLM head so `SparseAnnotator` runs a real SPLADE projection over the bundle.
fn make_sparse_bundle(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-example-os-sparse-{}-{name}", std::process::id())));
    let base = testdata().join("tiny-bert-bundle");
    for f in ["tokenizer.json", "reference/reference.safetensors"] {
        fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        fs::copy(base.join(f), dir.join(f)).unwrap();
    }
    let src = fs::read(base.join("weights/model.safetensors")).unwrap();
    let n = u64::from_le_bytes(src[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, Value> = serde_json::from_slice(&src[8..8 + n]).unwrap();
    let mut data = src[8 + n..].to_vec();
    let lin = |start: f32, end: f32, count: usize| {
        (0..count)
            .flat_map(|i| {
                let t = i as f32 / (count - 1) as f32;
                (start + (end - start) * t).to_le_bytes()
            })
            .collect::<Vec<u8>>()
    };
    for (tensor, shape, bytes) in [
        ("mlm.transform.weight", vec![32, 32], lin(-0.2, 0.3, 1024)),
        ("mlm.transform.bias", vec![32], lin(-0.1, 0.1, 32)),
        ("mlm.transform.LayerNorm.weight", vec![32], lin(0.8, 1.2, 32)),
        ("mlm.transform.LayerNorm.bias", vec![32], lin(-0.05, 0.05, 32)),
        ("mlm.decoder.bias", vec![30522], lin(-0.06, 0.06, 30522)),
    ] {
        let at = data.len();
        data.extend(bytes);
        header.insert(tensor.into(), json!({ "dtype": "F32", "shape": shape, "data_offsets": [at, data.len()] }));
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut weights = (h.len() as u64).to_le_bytes().to_vec();
    weights.extend(h);
    weights.extend(data);
    fs::create_dir_all(dir.join("weights")).unwrap();
    fs::write(dir.join("weights/model.safetensors"), &weights).unwrap();

    let mut m: Value = serde_json::from_slice(&fs::read(base.join("manifest.json")).unwrap()).unwrap();
    m["embed"]["sparse"] = json!({ "pooling": "SPARSE_POOLING_MAXLOG" });
    let tn = m["artifacts"][0]["tensor_names"].as_object_mut().unwrap();
    tn.insert("mlm_transform_weight".into(), json!("mlm.transform.weight"));
    tn.insert("mlm_transform_bias".into(), json!("mlm.transform.bias"));
    tn.insert("mlm_transform_ln_weight".into(), json!("mlm.transform.LayerNorm.weight"));
    tn.insert("mlm_transform_ln_bias".into(), json!("mlm.transform.LayerNorm.bias"));
    tn.insert("mlm_decoder_bias".into(), json!("mlm.decoder.bias"));
    let w = m["files"].as_array_mut().unwrap().iter_mut().find(|f| f["path"] == "weights/model.safetensors").unwrap();
    w["size"] = json!(weights.len());
    w["sha256"] = json!(turbo::bundle::sha256_hex(&weights));
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

/// Builds a real `TASK_RERANK` (`PAIR_BERT`) bundle in a scratch directory from
/// `testdata/tiny-bert-bundle` and `testdata/tiny-rerank-reference`, matching
/// `server/tests/common/mod.rs`.
fn make_rerank_bundle(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-example-os-rerank-{}-{name}", std::process::id())));
    let tiny = testdata().join("tiny-bert-bundle");
    let reference = testdata().join("tiny-rerank-reference");
    fs::create_dir_all(dir.join("weights")).unwrap();
    fs::create_dir_all(dir.join("reference")).unwrap();

    let mut files = Vec::new();
    for (src, dest) in [
        (tiny.join("tokenizer.json"), "tokenizer.json"),
        (tiny.join("weights/model.safetensors"), "weights/model.safetensors"),
        (reference.join("head.safetensors"), "weights/head.safetensors"),
        (reference.join("reference.safetensors"), "reference/reference.safetensors"),
    ] {
        let bytes = fs::read(src).unwrap();
        fs::write(dir.join(dest), &bytes).unwrap();
        files.push(json!({
            "path": dest,
            "size": bytes.len(),
            "sha256": turbo::bundle::sha256_hex(&bytes),
        }));
    }

    let mut m: Value = serde_json::from_slice(&fs::read(tiny.join("manifest.json")).unwrap()).unwrap();
    m.as_object_mut().unwrap().remove("embed");
    m["task"] = "TASK_RERANK".into();
    m["model"]["id"] = "cross-encoder/ms-marco-MiniLM-L6-v2".into();
    m["reference"]["cases"] = serde_json::from_slice(&fs::read(reference.join("cases.json")).unwrap()).unwrap();
    m["rerank"] = json!({
        "max_seq": 32,
        "max_batch": 4,
        "query_tokens": 8,
        "pair_template": "PAIR_BERT",
    });
    m["classifier"] = json!({ "kind": "CLASSIFIER_SEQUENCE", "labels": ["LABEL_0"] });
    m["artifacts"][0]["files"] = json!(["weights/model.safetensors", "weights/head.safetensors"]);
    let names = m["artifacts"][0]["tensor_names"].as_object_mut().unwrap();
    for (k, v) in [
        ("pooler_weight", "bert.pooler.dense.weight"),
        ("pooler_bias", "bert.pooler.dense.bias"),
        ("classifier_weight", "classifier.weight"),
        ("classifier_bias", "classifier.bias"),
    ] {
        names.insert(k.into(), v.into());
    }
    m["files"] = files.into();
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

#[tokio::test]
async fn opensearch_hybrid_projection_and_real_rerank_and_highlight() {
    let embed_dir = make_sparse_bundle("embed");
    let rerank_dir = make_rerank_bundle("pair-bert");

    let pipeline = OpenSearchPipeline::open(&embed_dir, &embed_dir, 32).unwrap();
    let docs = [
        ("doc-a", "TurboEmbed runs native embeddings and rerankers on CPU and GPU. Fast native inference."),
        ("doc-b", "OpenSearch hybrid search merges BM25, SPLADE rank features and kNN vectors."),
    ];
    let projected = pipeline.project_documents(&docs).unwrap();
    assert_eq!(projected.len(), 2);
    for p in &projected {
        assert_eq!(p.dense.len(), 32);
        let norm: f32 = p.dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "doc {} vector not unit normalized: {norm}", p.id);
        assert!(!p.sparse_terms.is_empty());
        assert!(p.sparse_terms.len() <= 32);
        assert!(p.sparse_terms.keys().all(|k| k.starts_with("#tok_")));
        assert!(p.sparse_terms.values().all(|&w| w.is_finite() && w > 0.0));
    }

    let mapping = index_mapping(32);
    assert_eq!(mapping["mappings"]["properties"]["embedding"]["dimension"], 32);
    assert_eq!(mapping["mappings"]["properties"]["sparse_terms"]["type"], "rank_features");

    let ndjson = bulk_ndjson("docs", &projected);
    let lines: Vec<&str> = ndjson.lines().collect();
    assert_eq!(lines.len(), 4);
    // Each action line names its own document and the next line is that
    // document's text, terms and vector.
    assert_ne!(projected[0].dense, projected[1].dense, "two documents share one dense vector");
    for (pair, doc) in lines.chunks(2).zip(&projected) {
        let action: Value = serde_json::from_str(pair[0]).unwrap();
        assert_eq!(action, json!({ "index": { "_index": "docs", "_id": doc.id } }));
        let body: Value = serde_json::from_str(pair[1]).unwrap();
        assert_eq!(body["content"], json!(doc.content));
        assert_eq!(body["embedding"], json!(doc.dense));
        assert_eq!(body["sparse_terms"], json!(doc.sparse_terms));
    }

    let pipeline_cfg = search_pipeline();
    assert_eq!(
        pipeline_cfg["phase_results_processors"][0]["score-ranker-processor"]["combination"]["technique"],
        "rrf"
    );

    let (q_dense, q_sparse) = pipeline.encode_query("native embeddings").unwrap();
    assert!(!q_sparse.is_empty());
    let query = hybrid_query("native embeddings", &q_dense, &q_sparse, 5);
    let subqueries = query["query"]["hybrid"]["queries"].as_array().unwrap();
    assert_eq!(subqueries.len(), 3);
    let should = subqueries[1]["bool"]["should"].as_array().unwrap();
    assert_eq!(should.len(), q_sparse.len());
    for (clause, (term, weight)) in should.iter().zip(&q_sparse) {
        assert_eq!(clause["rank_feature"]["linear"], json!({}));
        assert_eq!(clause["rank_feature"]["field"], json!(format!("sparse_terms.{term}")));
        assert_eq!(clause["rank_feature"]["boost"], json!(weight));
    }
    assert_eq!(subqueries[0], json!({ "match": { "content": "native embeddings" } }));
    assert_eq!(subqueries[2], json!({ "knn": { "embedding": { "vector": q_dense, "k": 5 } } }));

    // Start an in-process turbo-kserve server with BOTH the rerank model and
    // embed model loaded, and call the real RerankAndHighlight RPC.
    let models = vec![
        ModelConfig::parse(&format!("name=rerank,bundle={},device=cpu,sessions=1", rerank_dir.display())).unwrap(),
        ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", embed_dir.display())).unwrap(),
    ];
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
        .await
        .unwrap();
    server.load().await.unwrap();

    let url = format!("http://{}", server.local_addr());
    let mut client = AnalysisServiceClient::connect(url).await.unwrap();
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.bundles.len(), 2);

    let req = rerank_request("rerank", "tiny-bert", "native embeddings", &projected);
    assert_eq!(req.candidates.len(), 2);

    let resp = client.rerank_and_highlight(req).await.unwrap().into_inner();
    assert_eq!(resp.results.len(), 2);

    let by_id: BTreeMap<&str, &str> = docs.iter().copied().collect();
    let returned_ids: BTreeSet<&str> = resp.results.iter().map(|r| r.doc_id.as_str()).collect();
    let expected_ids: BTreeSet<&str> = by_id.keys().copied().collect();
    assert_eq!(returned_ids, expected_ids, "returned doc_ids must match the input candidates");

    let mut total_highlights = 0usize;
    for r in &resp.results {
        assert!(r.raw_logit.is_finite(), "raw_logit must be finite for {}", r.doc_id);
        assert!(
            (0.0..=1.0).contains(&r.calibrated_probability),
            "calibrated_probability out of [0, 1] for {}: {}",
            r.doc_id,
            r.calibrated_probability
        );
        let text = by_id[r.doc_id.as_str()];
        for h in &r.highlights {
            total_highlights += 1;
            let start = h.span_start as usize;
            let end = h.span_end as usize;
            assert!(start < end && end <= text.len(), "span {start}..{end} out of bounds for {}", r.doc_id);
            assert!(
                text.is_char_boundary(start) && text.is_char_boundary(end),
                "span {start}..{end} not on UTF-8 boundary for {}",
                r.doc_id
            );
            assert_eq!(&text[start..end], h.surface, "highlight surface mismatch for {}", r.doc_id);
        }
    }
    assert!(total_highlights > 0, "RerankAndHighlight should produce at least one highlight span");
    server.stop().await;
}
