//! Dense passage vectors + calibrated `u8`-quantized SPLADE sparse impacts
//! (`SparseAnnotator` + `ImpactQuantizer`) formatted for Qdrant
//! (`PUT /collections/{name}`, `PUT /collections/{name}/points`, and hybrid
//! prefetch + RRF `POST /collections/{name}/points/query`).

use std::path::Path;

use serde_json::{Value, json};
use turbo::manifest::PromptRole;
use turbo_analysis::{Annotator, Document, Ix, Span, Spans, View};
use turbo_analysis_embed::{
    EncoderOptions, ImpactBits, ImpactQuantizer, Input, QuantizedSparseTerms, SparseAnnotator, SparseOptions,
    SubwordAnnotator, VectorAnnotator, VectorOptions,
};
use turbo_analysis_layers::{Chunks, SparseTerms};

/// Quantized sparse vector in Qdrant's `{indices, values}` layout.
#[derive(Debug, Clone)]
pub struct QuantizedSparse {
    pub indices: Vec<u32>,
    /// Calibrated `u8` impacts in `1..=255`, emitted as floats for Qdrant.
    pub values: Vec<f32>,
}

impl QuantizedSparse {
    /// Converts library [`QuantizedSparseTerms`] into Qdrant's `{indices, values}` form.
    pub fn from_terms(terms: &QuantizedSparseTerms) -> Self {
        Self {
            indices: terms.impacts().iter().map(|&(id, _)| id).collect(),
            values: terms.impacts().iter().map(|&(_, q)| f32::from(q)).collect(),
        }
    }
}

/// One passage encoded for Qdrant hybrid upsert.
#[derive(Debug, Clone)]
pub struct QdrantPoint {
    pub id: u64,
    pub text: String,
    pub dense: Vec<f32>,
    pub sparse: QuantizedSparse,
}

/// In-process TurboEmbed pipeline that embeds each passage directly and runs
/// `SparseAnnotator` for SPLADE sparse terms.
pub struct QdrantPipeline {
    embed_subwords: SubwordAnnotator,
    vectors_doc: VectorAnnotator,
    vectors_query: VectorAnnotator,
    sparse_subwords: SubwordAnnotator,
    sparse_doc: SparseAnnotator,
    sparse_query: SparseAnnotator,
}

impl QdrantPipeline {
    /// Opens the dense embedding bundle and SPLADE sparse bundle (which may be
    /// the same bundle when it carries both an embedding encoder and an MLM head).
    pub fn open(embed_bundle: &Path, sparse_bundle: &Path) -> Result<Self, String> {
        let embed_subwords = SubwordAnnotator::open(embed_bundle).map_err(|e| e.to_string())?;
        let vec_doc_opts = VectorOptions {
            encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
            prompt: PromptRole::Document,
            ..VectorOptions::default()
        };
        let vec_query_opts = VectorOptions { prompt: PromptRole::Query, ..vec_doc_opts.clone() };
        let vectors_doc = VectorAnnotator::open(embed_bundle, &vec_doc_opts).map_err(|e| e.to_string())?;
        let vectors_query = VectorAnnotator::open(embed_bundle, &vec_query_opts).map_err(|e| e.to_string())?;

        let sparse_subwords = SubwordAnnotator::open(sparse_bundle).map_err(|e| e.to_string())?;
        let sp_doc_opts = SparseOptions {
            encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
            prompt: PromptRole::Document,
            top_k: 0,
            floor: 0.0,
        };
        let sp_query_opts = SparseOptions { prompt: PromptRole::Query, ..sp_doc_opts.clone() };
        let sparse_doc = SparseAnnotator::open(sparse_bundle, &sp_doc_opts).map_err(|e| e.to_string())?;
        let sparse_query = SparseAnnotator::open(sparse_bundle, &sp_query_opts).map_err(|e| e.to_string())?;

        Ok(Self { embed_subwords, vectors_doc, vectors_query, sparse_subwords, sparse_doc, sparse_query })
    }

    /// Encodes `passages` directly into dense vectors and calibrated `u8`
    /// SPLADE sparse impacts via [`ImpactQuantizer`], returning both the points
    /// and the calibrated quantizer for query-side encoding.
    pub fn encode_passages(
        &self,
        passages: &[&str],
        max_terms: u32,
    ) -> Result<(Vec<QdrantPoint>, ImpactQuantizer), String> {
        let mut dense_vecs = Vec::with_capacity(passages.len());
        let mut raw_sparse = Vec::with_capacity(passages.len());
        let mut cal_weights = Vec::new();

        for &passage in passages {
            dense_vecs.push(embed_whole_text(&self.embed_subwords, &self.vectors_doc, passage)?);
            let terms = encode_sparse_layer(&self.sparse_subwords, &self.sparse_doc, passage)?;
            let (_, weights) = terms.entries(Ix::new(0));
            cal_weights.extend_from_slice(weights);
            raw_sparse.push(terms);
        }

        let quantizer = ImpactQuantizer::calibrate(ImpactBits::U8, &cal_weights, 0.999)
            .and_then(|q| q.with_pruning(max_terms, max_terms, 0.0))
            .map_err(|e| e.to_string())?;

        let mut points = Vec::with_capacity(passages.len());
        for (idx, ((&passage, dense), terms)) in passages.iter().zip(dense_vecs).zip(raw_sparse.iter()).enumerate() {
            let quantized = self.sparse_doc.quantize_doc(terms, &quantizer).map_err(|e| e.to_string())?;
            points.push(QdrantPoint {
                id: (idx + 1) as u64,
                text: passage.to_owned(),
                dense,
                sparse: QuantizedSparse::from_terms(&quantized),
            });
        }
        Ok((points, quantizer))
    }

    /// Encodes a query into a dense vector and calibrated `u8` quantized SPLADE
    /// sparse vector using `quantizer` from [`Self::encode_passages`].
    pub fn encode_query(
        &self,
        query: &str,
        quantizer: &ImpactQuantizer,
    ) -> Result<(Vec<f32>, QuantizedSparse), String> {
        let dense = embed_whole_text(&self.embed_subwords, &self.vectors_query, query)?;
        let terms = encode_sparse_layer(&self.sparse_subwords, &self.sparse_query, query)?;
        let quantized = self.sparse_query.quantize_query(&terms, quantizer).map_err(|e| e.to_string())?;
        Ok((dense, QuantizedSparse::from_terms(&quantized)))
    }
}

fn embed_whole_text(subwords: &SubwordAnnotator, vectors: &VectorAnnotator, text: &str) -> Result<Vec<f32>, String> {
    let doc = Document::new(text);
    let view = doc.get::<View>().ok_or("missing View layer")?;
    let pieces = subwords.pieces(view).map_err(|e| e.to_string())?;
    let mut whole = Spans::<Chunks>::new(view.id());
    whole.push(Span::new(0, text.len() as u32));
    let input = Input { subwords: &pieces, sentences: None, chunks: Some(&whole), levels: None };
    let output = vectors.embed("passage_vectors", &[input]).remove(0).map_err(|e| e.to_string())?;
    let layer = output.chunks.ok_or("missing whole-passage vector")?;
    if layer.data.is_empty() {
        return Err("passage produced no dense vector".into());
    }
    Ok(layer.data)
}

fn encode_sparse_layer(
    subwords: &SubwordAnnotator,
    sparse: &SparseAnnotator,
    text: &str,
) -> Result<SparseTerms<View>, String> {
    let doc = Document::new(text);
    let view = doc.get::<View>().ok_or("missing View layer")?;
    let pieces = subwords.pieces(view).map_err(|e| e.to_string())?;
    let (terms,) = sparse.annotate((view, &pieces)).map_err(|e| e.to_string())?;
    Ok(terms)
}

/// `PUT /collections/{name}` payload with named dense + calibrated `u8` SPLADE
/// sparse vector spaces (unmodified dot-product scoring, no BM25 IDF modifier).
pub fn collection_payload(dim: usize) -> Value {
    json!({
        "vectors": {
            "dense": { "size": dim, "distance": "Cosine" }
        },
        "sparse_vectors": {
            "splade": {
                "index": { "datatype": "uint8" }
            }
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

/// `POST /collections/{name}/points/query` payload for dense + SPLADE RRF fusion.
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
