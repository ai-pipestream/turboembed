use std::path::PathBuf;

use turbo_example_qdrant::{collection_payload, encode_passages, hybrid_query_payload, pipeline, upsert_payload};

fn bundle() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

#[test]
fn qdrant_dense_and_quantized_sparse_smoke() {
    let analyzer = pipeline(&bundle()).unwrap();
    let passages = [
        "TurboEmbed embeds text natively on CUDA, Metal, Level Zero, NPU and CPU.",
        "Quantized sparse impacts fit directly into Qdrant named sparse vectors.",
    ];
    let points = encode_passages(&analyzer, &passages, 32).unwrap();
    assert_eq!(points.len(), 2);
    for p in &points {
        assert_eq!(p.dense.len(), 32);
        assert!(!p.sparse.indices.is_empty());
        assert_eq!(p.sparse.indices.len(), p.sparse.values.len());
        assert!(p.sparse.indices.windows(2).all(|w| w[0] < w[1]));
        assert!(p.sparse.values.iter().all(|&v| (1.0..=255.0).contains(&v)));
    }
    let col = collection_payload(32);
    assert_eq!(col["vectors"]["dense"]["size"], 32);
    assert_eq!(col["sparse_vectors"]["splade"]["modifier"], "idf");

    let upsert = upsert_payload(&points);
    assert_eq!(upsert["points"].as_array().unwrap().len(), 2);
    assert_eq!(upsert["points"][0]["id"], 1);

    let query = hybrid_query_payload(&points[0].dense, &points[0].sparse, 5);
    assert_eq!(query["query"]["fusion"], "rrf");
    assert_eq!(query["prefetch"].as_array().unwrap().len(), 2);
}
