//! Dense vectors + calibrated quantized sparse impacts formatted for Qdrant
//! (`PUT /collections/{name}`, `PUT /collections/{name}/points`, and hybrid
//! prefetch + RRF `POST /collections/{name}/points/query`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use turbo_analysis::{Analyzer, Document, Layer};
use turbo_analysis_embed::{EncoderOptions, SentenceVectors, SubwordAnnotator, VectorAnnotator, VectorOptions};
use turbo_analysis_layers::{Sentences, Subwords, Vectors};

/// Quantized sparse vector in Qdrant's `{indices, values}` layout.
#[derive(Debug, Clone)]
pub struct QuantizedSparse {
    pub indices: Vec<u32>,
    /// Calibrated quantized impacts in `1..=255`, emitted as floats for Qdrant.
    pub values: Vec<f32>,
}

/// One passage encoded for Qdrant hybrid upsert.
#[derive(Debug, Clone)]
pub struct QdrantPoint {
    pub id: u64,
    pub text: String,
    pub dense: Vec<f32>,
    pub sparse: QuantizedSparse,
}

/// Builds a TurboEmbed analyzer producing sentence-level dense vectors and
/// model subwords in one pass.
pub fn pipeline(bundle: &Path) -> Result<Analyzer, String> {
    let options = VectorOptions {
        encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
        ..VectorOptions::default()
    };
    let vectors = Arc::new(VectorAnnotator::open(bundle, &options).map_err(|e| e.to_string())?);
    Analyzer::builder()
        .add(turbo_sentdetect::RuleSentenceDetector::new("en"))
        .add(turbo_tokenize::SimpleTokenizer::default())
        .add(SubwordAnnotator::open(bundle).map_err(|e| e.to_string())?)
        .add(SentenceVectors(vectors))
        .build()
        .map_err(|e| e.to_string())
}

/// Quantizes raw positive term impacts onto `1..=255` relative to `max_impact`,
/// keeping the top `max_terms` by weight, returned sorted by token index.
pub fn quantize_impacts(raw: &BTreeMap<u32, f32>, max_impact: f32, max_terms: usize) -> QuantizedSparse {
    let scale = if max_impact > 0.0 { 255.0 / max_impact } else { 1.0 };
    let mut scored: Vec<(u32, u8)> = raw
        .iter()
        .filter(|(_, w)| **w > 0.0)
        .map(|(&id, &w)| (id, (w * scale).round().clamp(1.0, 255.0) as u8))
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(max_terms);
    scored.sort_by_key(|&(id, _)| id);
    QuantizedSparse {
        indices: scored.iter().map(|&(id, _)| id).collect(),
        values: scored.iter().map(|&(_, q)| f32::from(q)).collect(),
    }
}

/// Encodes `passages` into [`QdrantPoint`] entries with dense vectors and
/// calibrated quantized subword impacts.
pub fn encode_passages(analyzer: &Analyzer, passages: &[&str], max_terms: usize) -> Result<Vec<QdrantPoint>, String> {
    let mut points = Vec::with_capacity(passages.len());
    for (idx, &passage) in passages.iter().enumerate() {
        let mut docs = [Document::new(passage)];
        analyzer.run(&mut docs).remove(0).map_err(|e| e.to_string())?;
        let [doc] = docs;
        let sents = doc.get::<Sentences>().ok_or("missing Sentences layer")?;
        let vecs = doc.get::<Vectors<Sentences>>().ok_or("missing Vectors<Sentences> layer")?;
        let subwords = doc.get::<Subwords>().ok_or("missing Subwords layer")?;
        if sents.is_empty() || vecs.data.is_empty() {
            return Err(format!("passage {idx} produced no vectors"));
        }
        let dim = vecs.dim as usize;
        // Mean-pool sentence vectors for the passage and renormalize.
        let mut dense = vec![0.0f32; dim];
        let count = vecs.data.len() / dim;
        for row in 0..count {
            for d in 0..dim {
                dense[d] += vecs.data[row * dim + d];
            }
        }
        let norm: f32 = dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut dense {
                *v /= norm;
            }
        }
        let mut raw_weights: BTreeMap<u32, f32> = BTreeMap::new();
        for &tid in &subwords.ids {
            if let Ok(id) = u32::try_from(tid) {
                *raw_weights.entry(id).or_insert(0.0) += 1.0;
            }
        }
        for w in raw_weights.values_mut() {
            *w = (1.0 + *w).ln();
        }
        let max_w = raw_weights.values().copied().fold(0.0f32, f32::max);
        let sparse = quantize_impacts(&raw_weights, max_w, max_terms);
        points.push(QdrantPoint { id: (idx + 1) as u64, text: passage.to_owned(), dense, sparse });
    }
    Ok(points)
}

/// `PUT /collections/{name}` payload with named dense + sparse vector spaces.
pub fn collection_payload(dim: usize) -> Value {
    json!({
        "vectors": {
            "dense": { "size": dim, "distance": "Cosine" }
        },
        "sparse_vectors": {
            "splade": { "modifier": "idf" }
        }
    })
}

/// `PUT /collections/{name}/points` payload for upserting `points`.
pub fn upsert_payload(points: &[QdrantPoint]) -> Value {
    let items: Vec<Value> = points
        .iter()
        .map(|p| {
            json!({
                "id": p.id,
                "vector": {
                    "dense": p.dense,
                    "splade": {
                        "indices": p.sparse.indices,
                        "values": p.sparse.values
                    }
                },
                "payload": { "text": p.text }
            })
        })
        .collect();
    json!({ "points": items })
}

/// `POST /collections/{name}/points/query` payload for dense + sparse RRF fusion.
pub fn hybrid_query_payload(dense: &[f32], sparse: &QuantizedSparse, limit: usize) -> Value {
    json!({
        "prefetch": [
            { "query": dense, "using": "dense", "limit": limit * 4 },
            {
                "query": { "indices": sparse.indices, "values": sparse.values },
                "using": "splade",
                "limit": limit * 4
            }
        ],
        "query": { "fusion": "rrf" },
        "limit": limit,
        "with_payload": true
    })
}
