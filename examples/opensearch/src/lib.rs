//! OpenSearch hybrid index projection (`text` BM25 + `rank_features` SPLADE
//! sparse terms + `knn_vector` dense passage vectors) paired with
//! `turbo-kserve`'s `RerankAndHighlight` gRPC service.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};
use turbo::manifest::PromptRole;
use turbo_analysis::{Annotator, Document, Ix, Span, Spans, View};
use turbo_analysis_embed::{
    EncoderOptions, Input, SparseAnnotator, SparseOptions, SubwordAnnotator, VectorAnnotator, VectorOptions,
    format_compact_token_key,
};
use turbo_analysis_layers::{Chunks, SparseTerms};
use turbo_kserve::proto::result::{
    OffsetMode, RerankAndHighlightRequest, RerankCandidateInputProto, RerankHighlightMode,
};

/// One projected document ready for OpenSearch `_bulk` indexing.
#[derive(Debug, Clone)]
pub struct ProjectedDoc {
    pub id: String,
    pub content: String,
    pub dense: Vec<f32>,
    /// Positive SPLADE term weights keyed by compact token id (`#tok_<vocab_id>`).
    pub sparse_terms: BTreeMap<String, f32>,
}

/// In-process TurboEmbed pipeline that embeds each document directly and runs
/// `SparseAnnotator` for SPLADE `rank_features` weights.
pub struct OpenSearchPipeline {
    embed_subwords: SubwordAnnotator,
    vectors_doc: VectorAnnotator,
    vectors_query: VectorAnnotator,
    sparse_subwords: SubwordAnnotator,
    sparse_doc: SparseAnnotator,
    sparse_query: SparseAnnotator,
}

impl OpenSearchPipeline {
    /// Opens the dense embedding bundle and SPLADE sparse bundle (which may be
    /// the same bundle when it carries both an embedding encoder and an MLM head).
    pub fn open(embed_bundle: &Path, sparse_bundle: &Path, sparse_top_k: u32) -> Result<Self, String> {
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
            top_k: sparse_top_k,
            floor: 0.0,
        };
        let sp_query_opts = SparseOptions { prompt: PromptRole::Query, ..sp_doc_opts.clone() };
        let sparse_doc = SparseAnnotator::open(sparse_bundle, &sp_doc_opts).map_err(|e| e.to_string())?;
        let sparse_query = SparseAnnotator::open(sparse_bundle, &sp_query_opts).map_err(|e| e.to_string())?;

        Ok(Self { embed_subwords, vectors_doc, vectors_query, sparse_subwords, sparse_doc, sparse_query })
    }

    /// Projects `(id, text)` pairs into OpenSearch hybrid documents with direct
    /// whole-passage dense vectors and SPLADE `rank_features` weights.
    pub fn project_documents(&self, docs: &[(&str, &str)]) -> Result<Vec<ProjectedDoc>, String> {
        let mut out = Vec::with_capacity(docs.len());
        for &(id, text) in docs {
            let dense = embed_whole_text(&self.embed_subwords, &self.vectors_doc, text)?;
            let sparse_terms = encode_sparse_map(&self.sparse_subwords, &self.sparse_doc, text)?;
            out.push(ProjectedDoc { id: id.to_owned(), content: text.to_owned(), dense, sparse_terms });
        }
        Ok(out)
    }

    /// Encodes a query into a dense vector and SPLADE `rank_feature` weights
    /// ready to pass to [`hybrid_query`].
    pub fn encode_query(&self, query: &str) -> Result<(Vec<f32>, BTreeMap<String, f32>), String> {
        let dense = embed_whole_text(&self.embed_subwords, &self.vectors_query, query)?;
        let sparse = encode_sparse_map(&self.sparse_subwords, &self.sparse_query, query)?;
        Ok((dense, sparse))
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
        return Err("document produced no dense vector".into());
    }
    Ok(layer.data)
}

fn encode_sparse_map(
    subwords: &SubwordAnnotator,
    sparse: &SparseAnnotator,
    text: &str,
) -> Result<BTreeMap<String, f32>, String> {
    let doc = Document::new(text);
    let view = doc.get::<View>().ok_or("missing View layer")?;
    let pieces = subwords.pieces(view).map_err(|e| e.to_string())?;
    let (terms,): (SparseTerms<View>,) = sparse.annotate((view, &pieces)).map_err(|e| e.to_string())?;
    let (ids, weights) = terms.entries(Ix::new(0));
    Ok(ids.iter().copied().zip(weights.iter().copied()).map(|(id, w)| (format_compact_token_key(id), w)).collect())
}

/// OpenSearch index mapping with `text` (BM25), `rank_features` (SPLADE sparse),
/// and `knn_vector` (dense HNSW).
pub fn index_mapping(dim: usize) -> Value {
    json!({
        "settings": { "index": { "knn": true } },
        "mappings": {
            "properties": {
                "content": { "type": "text" },
                "sparse_terms": { "type": "rank_features" },
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dim,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "lucene"
                    }
                }
            }
        }
    })
}

/// Formats `docs` as an OpenSearch `_bulk` NDJSON request body.
pub fn bulk_ndjson(index: &str, docs: &[ProjectedDoc]) -> String {
    let mut out = String::new();
    for doc in docs {
        let action = json!({ "index": { "_index": index, "_id": doc.id } });
        let body = json!({
            "content": doc.content,
            "sparse_terms": doc.sparse_terms,
            "embedding": doc.dense,
        });
        out.push_str(&action.to_string());
        out.push('\n');
        out.push_str(&body.to_string());
        out.push('\n');
    }
    out
}

/// OpenSearch `PUT /_search/pipeline/hybrid-rrf` payload combining the hybrid
/// sub-queries with Reciprocal Rank Fusion (`score-ranker-processor`).
pub fn search_pipeline() -> Value {
    json!({
        "description": "Reciprocal Rank Fusion over BM25, SPLADE rank_features, and kNN",
        "phase_results_processors": [
            {
                "score-ranker-processor": {
                    "combination": {
                        "technique": "rrf",
                        "rank_constant": 60
                    }
                }
            }
        ]
    })
}

/// OpenSearch hybrid query combining BM25, linear SPLADE `rank_feature`
/// clauses (`weight * doc_val`), and dense `knn` retrieval.
pub fn hybrid_query(query_text: &str, query_dense: &[f32], query_sparse: &BTreeMap<String, f32>, k: usize) -> Value {
    let mut sparse_should: Vec<Value> = query_sparse
        .iter()
        .map(|(term, weight)| {
            json!({
                "rank_feature": {
                    "field": format!("sparse_terms.{term}"),
                    "linear": {},
                    "boost": weight
                }
            })
        })
        .collect();
    if sparse_should.is_empty() {
        sparse_should.push(json!({ "match_none": {} }));
    }
    json!({
        "size": k,
        "query": {
            "hybrid": {
                "queries": [
                    { "match": { "content": query_text } },
                    { "bool": { "should": sparse_should } },
                    { "knn": { "embedding": { "vector": query_dense, "k": k } } }
                ]
            }
        }
    })
}

/// Builds a `turbo-kserve` `RerankAndHighlightRequest` over OpenSearch
/// candidates for second-stage reranking and highlight extraction.
pub fn rerank_request(
    rerank_model: &str,
    embed_model: &str,
    query: &str,
    candidates: &[ProjectedDoc],
) -> RerankAndHighlightRequest {
    RerankAndHighlightRequest {
        rerank_model: rerank_model.to_owned(),
        embed_model: embed_model.to_owned(),
        query: query.to_owned(),
        candidates: candidates
            .iter()
            .map(|c| RerankCandidateInputProto { doc_id: c.id.clone(), text: c.content.clone(), ..Default::default() })
            .collect(),
        highlight_mode: RerankHighlightMode::RangePool as i32,
        highlight_top_k: 5,
        max_snippets_per_candidate: 1,
        offsets: OffsetMode::Utf8 as i32,
        ..Default::default()
    }
}
