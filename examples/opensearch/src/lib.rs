//! OpenSearch hybrid index projection (`text` BM25 + `rank_features` sparse +
//! `knn_vector` dense) paired with `turbo-kserve`'s `RerankAndHighlight`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use turbo_analysis::{Analyzer, Document};
use turbo_analysis_embed::{EncoderOptions, SentenceVectors, SubwordAnnotator, VectorAnnotator, VectorOptions};
use turbo_analysis_layers::{Sentences, Tokens, Vectors};
use turbo_kserve::proto::result::{
    OffsetMode, RerankAndHighlightRequest, RerankCandidateInputProto, RerankHighlightMode,
};

/// One projected document ready for OpenSearch `_bulk` indexing.
#[derive(Debug, Clone)]
pub struct ProjectedDoc {
    pub id: String,
    pub content: String,
    pub dense: Vec<f32>,
    pub sparse_terms: BTreeMap<String, f32>,
}

/// Builds a TurboEmbed pipeline for dense vectors and lexical tokens.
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

/// Projects `(id, text)` pairs into OpenSearch hybrid documents.
pub fn project_documents(analyzer: &Analyzer, docs: &[(&str, &str)]) -> Result<Vec<ProjectedDoc>, String> {
    let mut out = Vec::with_capacity(docs.len());
    for &(id, text) in docs {
        let mut docs = [Document::new(text)];
        analyzer.run(&mut docs).remove(0).map_err(|e| e.to_string())?;
        let [doc] = docs;
        let vecs = doc.get::<Vectors<Sentences>>().ok_or("missing Vectors<Sentences> layer")?;
        let tokens = doc.get::<Tokens>().ok_or("missing Tokens layer")?;
        let dim = vecs.dim as usize;
        let rows = vecs.data.len() / dim;
        let mut dense = vec![0.0f32; dim];
        for r in 0..rows {
            for d in 0..dim {
                dense[d] += vecs.data[r * dim + d];
            }
        }
        let norm: f32 = dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut dense {
                *v /= norm;
            }
        }
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        for (_, sp) in tokens.spans.iter() {
            let w = text[sp.range()].to_ascii_lowercase();
            if w.len() >= 2 && w.chars().all(char::is_alphanumeric) {
                *counts.entry(w).or_insert(0) += 1;
            }
        }
        let sparse_terms = counts.into_iter().map(|(k, c)| (k, (1.0 + c as f32).ln())).collect();
        out.push(ProjectedDoc { id: id.to_owned(), content: text.to_owned(), dense, sparse_terms });
    }
    Ok(out)
}

/// OpenSearch index mapping with `text` (BM25), `rank_features` (SPLADE/sparse),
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

/// OpenSearch hybrid query combining BM25, sparse `rank_feature` clauses, and
/// dense `knn` retrieval.
pub fn hybrid_query(query_text: &str, query_dense: &[f32], query_sparse: &BTreeMap<String, f32>, k: usize) -> Value {
    let mut sparse_should: Vec<Value> = query_sparse
        .iter()
        .map(|(term, weight)| json!({ "rank_feature": { "field": format!("sparse_terms.{term}"), "boost": weight } }))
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
