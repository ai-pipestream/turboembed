use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo_example_qdrant::{QdrantPipeline, collection_payload, hybrid_query_payload, upsert_payload};
use turbo_scratch::Scratch;

fn tiny_bert() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

/// Copies `tiny-bert-bundle` to a scratch directory and appends a deterministic
/// MLM head so `SparseAnnotator` runs a real SPLADE projection over the bundle.
fn make_sparse_bundle(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-example-qdrant-{}-{name}", std::process::id())));
    let base = tiny_bert();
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

#[test]
fn qdrant_dense_and_calibrated_splade_smoke() {
    let bundle = make_sparse_bundle("smoke");
    let pipeline = QdrantPipeline::open(&bundle, &bundle).unwrap();
    let passages = [
        "TurboEmbed embeds text natively on CUDA, Metal, Level Zero, NPU and CPU.",
        "Calibrated SPLADE impacts fit directly into Qdrant named sparse vectors.",
    ];
    let (points, quantizer) = pipeline.encode_passages(&passages, 32).unwrap();
    assert_eq!(points.len(), 2);
    assert!(quantizer.w_max() > 0.0);
    for p in &points {
        assert_eq!(p.dense.len(), 32);
        let norm: f32 = p.dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "passage vector not unit normalized: {norm}");
        assert!(!p.sparse.indices.is_empty());
        assert!(p.sparse.indices.len() <= 32);
        assert_eq!(p.sparse.indices.len(), p.sparse.values.len());
        assert!(p.sparse.indices.windows(2).all(|w| w[0] < w[1]));
        assert!(p.sparse.values.iter().all(|&v| (1.0..=255.0).contains(&v)));
    }

    let col = collection_payload(32);
    assert_eq!(col["vectors"]["dense"]["size"], 32);
    assert!(col["sparse_vectors"]["splade"].get("modifier").is_none());
    assert_eq!(col["sparse_vectors"]["splade"]["index"]["datatype"], "uint8");

    let upsert = upsert_payload(&points);
    assert_eq!(upsert["points"].as_array().unwrap().len(), 2);
    assert_eq!(upsert["points"][0]["id"], 1);
    // Each point carries its own passage's vectors and text.
    assert_ne!(points[0].dense, points[1].dense, "two passages share one dense vector");
    for (item, point) in upsert["points"].as_array().unwrap().iter().zip(&points) {
        assert_eq!(item["vector"]["dense"], json!(point.dense));
        assert_eq!(item["vector"]["splade"]["indices"], json!(point.sparse.indices));
        assert_eq!(item["vector"]["splade"]["values"], json!(point.sparse.values));
        assert_eq!(item["payload"]["text"], json!(point.text));
    }

    let (q_dense, q_sparse) = pipeline.encode_query("native GPU embeddings", &quantizer).unwrap();
    assert_eq!(q_dense.len(), 32);
    assert!(!q_sparse.indices.is_empty());
    let (other_dense, _) = pipeline.encode_query("the harbour was quiet at dawn", &quantizer).unwrap();
    assert_ne!(q_dense, other_dense, "two different queries share one dense vector");
    assert!(q_sparse.values.iter().all(|&v| (1.0..=255.0).contains(&v)), "query impacts left the u8 range");
    let query = hybrid_query_payload(&q_dense, &q_sparse, 5);
    assert_eq!(query["query"]["fusion"], "rrf");
    assert_eq!(query["prefetch"].as_array().unwrap().len(), 2);
    assert_eq!(query["prefetch"][0]["using"], "dense");
    assert_eq!(query["prefetch"][0]["query"], json!(q_dense));
    assert_eq!(query["prefetch"][1]["using"], "splade");
    assert_eq!(query["prefetch"][1]["query"]["indices"], json!(q_sparse.indices));
    assert_eq!(query["prefetch"][1]["query"]["values"], json!(q_sparse.values));
}
