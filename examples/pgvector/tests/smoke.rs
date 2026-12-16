use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo::manifest::PromptRole;
use turbo_analysis::{Annotator, Document, Ix, View};
use turbo_analysis_embed::{EncoderOptions, SparseAnnotator, SparseOptions, SubwordAnnotator};
use turbo_analysis_layers::SparseTerms;
use turbo_example_pgvector::{PgPipeline, format_sparsevec, format_vector, hybrid_query_sql, schema_sql};
use turbo_scratch::Scratch;

fn tiny_bert() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

/// Copies `tiny-bert-bundle` to a scratch directory and appends a deterministic
/// MLM head so `SparseAnnotator` runs a real SPLADE projection over the bundle.
fn make_sparse_bundle(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-example-pgvector-{}-{name}", std::process::id())));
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

/// What `sparsevec` must hold for `text`: the library's own SPLADE terms,
/// each at its vocabulary id plus one, because `sparsevec` counts from 1.
fn sparsevec_terms(bundle: &Path, prompt: PromptRole, top_k: u32, text: &str) -> Vec<(u32, f32)> {
    let opts = SparseOptions {
        encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
        prompt,
        top_k,
        floor: 0.0,
    };
    let sparse = SparseAnnotator::open(bundle, &opts).unwrap();
    let doc = Document::new(text);
    let view = doc.get::<View>().unwrap();
    let pieces = SubwordAnnotator::open(bundle).unwrap().pieces(view).unwrap();
    let (terms,): (SparseTerms<View>,) = sparse.annotate((view, &pieces)).unwrap();
    let (ids, weights) = terms.entries(Ix::new(0));
    ids.iter().zip(weights).map(|(&id, &w)| (id + 1, w)).collect()
}

#[test]
fn pgvector_chunk_embed_and_sql_smoke() {
    let bundle = make_sparse_bundle("smoke");
    let text = "TurboEmbed runs bidirectional text encoders as native code with no Python runtime. \
                Single-pass range pooling produces one vector per chunk from one encoder forward pass. \
                Hybrid retrieval combines dense cosine similarity with SPLADE sparse weights in PostgreSQL.";
    let pipeline = PgPipeline::open(&bundle, &bundle, 64).unwrap();
    let vocab = pipeline.vocab_size();
    assert_eq!(vocab, 30_522);

    let rows = pipeline.chunk_and_embed("doc-1", text).unwrap();
    assert!(rows.len() >= 2, "three sentences over a 48-token budget make more than one chunk");
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.doc_id, "doc-1");
        assert_eq!(row.chunk_index, i);
        assert_eq!(&text[row.start_byte as usize..row.end_byte as usize], row.text);
        assert_eq!(row.dense.len(), 32);
        let norm: f32 = row.dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "chunk {i} vector not unit normalized: {norm}");
        assert!(!row.sparse.is_empty());
        assert!(row.sparse.len() <= 64);
        assert!(row.sparse.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(row.sparse.iter().all(|&(id, w)| (1..=vocab).contains(&id) && w.is_finite() && w > 0.0));
        let vec_lit = format_vector(&row.dense);
        assert!(vec_lit.starts_with('[') && vec_lit.ends_with(']'));
        let sp_lit = format_sparsevec(&row.sparse, row.vocab_size);
        assert!(sp_lit.starts_with('{') && sp_lit.ends_with("/30522"));
        // The row's terms are its own chunk's, not the document's, and
        // each sits one above its vocabulary id.
        let own = sparsevec_terms(&bundle, PromptRole::Document, 64, &row.text);
        assert_eq!(row.sparse, own, "chunk {i} does not carry its own text's terms at vocabulary id + 1");
        for later in &rows[i + 1..] {
            assert_ne!(row.dense, later.dense, "chunks {i} and {} share one dense vector", later.chunk_index);
        }
    }
    assert_eq!(format_vector(&[0.5, -0.25]), "[0.500000,-0.250000]");
    assert_eq!(format_sparsevec(&[(1, 0.5), (30_522, 1.0)], vocab), "{1:0.5000,30522:1.0000}/30522");

    let ddl = schema_sql(32, vocab);
    assert!(ddl.contains("vector(32)") && ddl.contains("sparsevec(30522)"));
    assert!(ddl.contains("USING hnsw (embedding vector_cosine_ops)"));
    assert!(ddl.contains("USING hnsw (sparse_terms sparsevec_ip_ops)"));
    let query_sql = hybrid_query_sql();
    assert_eq!(query_sql.matches("embedding <=> $1::vector").count(), 2);
    assert_eq!(query_sql.matches("sparse_terms <#> $2::sparsevec").count(), 2);
    assert_eq!(query_sql.matches("plainto_tsquery('english', $3::text)").count(), 2);
    // The full-text leg keeps its 40 best-ranked matches, not any 40 matches.
    assert!(query_sql.contains("@@ plainto_tsquery('english', $3::text) ORDER BY r LIMIT 40"));
}

#[test]
fn pgvector_query_sparse_lands_in_same_vocab_bucket_as_chunk() {
    let bundle = make_sparse_bundle("query");
    let text = "PostgreSQL vector search uses dense embeddings and SPLADE sparse terms for hybrid retrieval.";
    let pipeline = PgPipeline::open(&bundle, &bundle, 0).unwrap();
    let rows = pipeline.chunk_and_embed("doc-q", text).unwrap();
    assert!(!rows.is_empty());

    let query_sparse = pipeline.encode_query_sparse("retrieval").unwrap();
    assert!(!query_sparse.is_empty());
    assert_eq!(query_sparse, sparsevec_terms(&bundle, PromptRole::Query, 0, "retrieval"));
    assert!(query_sparse.windows(2).all(|w| w[0].0 < w[1].0));

    let query_lit = format_sparsevec(&query_sparse, pipeline.vocab_size());
    assert!(query_lit.starts_with('{') && query_lit.ends_with("/30522"));

    let chunk_buckets: BTreeSet<u32> = rows[0].sparse.iter().map(|&(id, _)| id).collect();
    let query_buckets: BTreeSet<u32> = query_sparse.iter().map(|&(id, _)| id).collect();
    let shared: Vec<u32> = chunk_buckets.intersection(&query_buckets).copied().collect();
    assert!(!shared.is_empty(), "query sparse terms should share vocab buckets with the matching chunk");
}
