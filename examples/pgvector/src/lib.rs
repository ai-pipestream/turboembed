//! DP chunking + single-pass chunk vectors + SPLADE sparse terms formatted
//! for PostgreSQL `pgvector` (`vector` + `sparsevec` + `tsvector` hybrid RRF).

use std::fmt::Write as _;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use turbo::manifest::PromptRole;
use turbo_analysis::{Analyzer, Annotator, Document, Ix, Layer, View};
use turbo_analysis_embed::{
    ChunkVectors, EncoderOptions, SentenceVectors, SparseAnnotator, SparseOptions, SubwordAnnotator, VectorAnnotator,
    VectorOptions,
};
use turbo_analysis_layers::{Chunks, SparseTerms, Vectors};
use turbo_chunker::{Budget, Chunker, Drift, DriftBoundaries};

/// Default chunk budget for the small test bundle (64-token context).
pub const BUDGET: Budget = Budget { max: 48, target: 28, size_weight: 1, overhead: 2 };

/// One chunk ready to upsert into PostgreSQL `pgvector`.
#[derive(Debug, Clone)]
pub struct PgChunkRow {
    pub doc_id: String,
    pub chunk_index: usize,
    pub start_byte: u32,
    pub end_byte: u32,
    pub text: String,
    pub dense: Vec<f32>,
    /// Sorted `(1-based pgvector sparsevec index, weight)` pairs from SPLADE.
    pub sparse: Vec<(u32, f32)>,
    pub vocab_size: u32,
}

/// In-process TurboEmbed pipeline combining DP chunking, single-pass dense
/// chunk vectors, and `SparseAnnotator` SPLADE sparse terms for both document
/// chunks and queries.
pub struct PgPipeline {
    analyzer: Analyzer,
    sparse_subwords: SubwordAnnotator,
    sparse_doc: SparseAnnotator,
    sparse_query: SparseAnnotator,
    vocab_size: u32,
}

impl PgPipeline {
    /// Opens the dense embedding bundle and SPLADE sparse bundle (which may be
    /// the same bundle when it carries both an embedding encoder and an MLM head).
    /// `sparse_top_k` keeps that many terms per chunk and query (0 keeps all);
    /// pgvector's HNSW index takes at most 1,000 non-zero `sparsevec` entries.
    pub fn open(embed_bundle: &Path, sparse_bundle: &Path, sparse_top_k: u32) -> Result<Self, String> {
        let vec_opts = VectorOptions {
            encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
            ..VectorOptions::default()
        };
        let vectors = Arc::new(VectorAnnotator::open(embed_bundle, &vec_opts).map_err(|e| e.to_string())?);
        let drift = Drift { window: NonZeroU32::new(2).expect("non-zero"), ..Drift::default() };
        let analyzer = Analyzer::builder()
            .add(turbo_sentdetect::RuleSentenceDetector::new("en"))
            .add(turbo_tokenize::SimpleTokenizer::default())
            .add(SubwordAnnotator::open(embed_bundle).map_err(|e| e.to_string())?)
            .add(SentenceVectors(Arc::clone(&vectors)))
            .add(DriftBoundaries { drift })
            .add(Chunker { budget: BUDGET })
            .add(ChunkVectors(vectors))
            .build()
            .map_err(|e| e.to_string())?;

        let sparse_subwords = SubwordAnnotator::open(sparse_bundle).map_err(|e| e.to_string())?;
        let doc_opts = SparseOptions {
            encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
            prompt: PromptRole::Document,
            top_k: sparse_top_k,
            floor: 0.0,
        };
        let query_opts = SparseOptions { prompt: PromptRole::Query, ..doc_opts.clone() };
        let sparse_doc = SparseAnnotator::open(sparse_bundle, &doc_opts).map_err(|e| e.to_string())?;
        let sparse_query = SparseAnnotator::open(sparse_bundle, &query_opts).map_err(|e| e.to_string())?;
        let vocab_size = sparse_doc.tokenizer().vocab_size();

        Ok(Self { analyzer, sparse_subwords, sparse_doc, sparse_query, vocab_size })
    }

    /// Vocabulary dimension of the sparse bundle, used as `sparsevec(V)`.
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Chunks `text`, computes single-pass dense chunk vectors, and encodes
    /// each chunk's learned SPLADE sparse terms into 1-based `sparsevec` pairs.
    pub fn chunk_and_embed(&self, doc_id: &str, text: &str) -> Result<Vec<PgChunkRow>, String> {
        let mut docs = [Document::new(text)];
        self.analyzer.run(&mut docs).remove(0).map_err(|e| e.to_string())?;
        let [doc] = docs;
        let chunks = doc.get::<Chunks>().ok_or("missing Chunks layer")?;
        let vecs = doc.get::<Vectors<Chunks>>().ok_or("missing Vectors<Chunks> layer")?;
        let dim = vecs.dim as usize;
        let mut rows = Vec::with_capacity(chunks.len());
        for (idx, (_, span)) in chunks.spans.iter().enumerate() {
            let chunk_text = &text[span.range()];
            let dense = vecs.data[idx * dim..(idx + 1) * dim].to_vec();
            let sparse = encode_sparse_pairs(&self.sparse_subwords, &self.sparse_doc, chunk_text)?;
            rows.push(PgChunkRow {
                doc_id: doc_id.to_owned(),
                chunk_index: idx,
                start_byte: span.start,
                end_byte: span.end,
                text: chunk_text.to_owned(),
                dense,
                sparse,
                vocab_size: self.vocab_size,
            });
        }
        Ok(rows)
    }

    /// Encodes a query string into sorted 1-based `(vocab_id + 1, weight)`
    /// pairs using the same SPLADE vocabulary as [`Self::chunk_and_embed`],
    /// ready to pass to [`format_sparsevec`] for `$2::sparsevec`.
    pub fn encode_query_sparse(&self, query: &str) -> Result<Vec<(u32, f32)>, String> {
        encode_sparse_pairs(&self.sparse_subwords, &self.sparse_query, query)
    }
}

fn encode_sparse_pairs(
    subwords: &SubwordAnnotator,
    sparse: &SparseAnnotator,
    text: &str,
) -> Result<Vec<(u32, f32)>, String> {
    let doc = Document::new(text);
    let view = doc.get::<View>().ok_or("missing View layer")?;
    let pieces = subwords.pieces(view).map_err(|e| e.to_string())?;
    let (terms,): (SparseTerms<View>,) = sparse.annotate((view, &pieces)).map_err(|e| e.to_string())?;
    let (ids, weights) = terms.entries(Ix::new(0));
    // pgvector sparsevec indices are 1-based (1..=vocab_size).
    Ok(ids.iter().copied().zip(weights.iter().copied()).map(|(id, w)| (id + 1, w)).collect())
}

/// Formats a dense vector as a `pgvector` literal: `[0.123456,-0.654321]`.
pub fn format_vector(values: &[f32]) -> String {
    let mut out = String::with_capacity(values.len() * 10 + 2);
    out.push('[');
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v:.6}");
    }
    out.push(']');
    out
}

/// Formats sparse `(1-based index, weight)` pairs as a `pgvector` `sparsevec`
/// literal: `{1:0.6931,42:1.0986}/30522`.
pub fn format_sparsevec(entries: &[(u32, f32)], vocab_size: u32) -> String {
    let mut out = String::new();
    out.push('{');
    for (i, &(idx, weight)) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{idx}:{weight:.4}");
    }
    let _ = write!(out, "}}/{vocab_size}");
    out
}

/// PostgreSQL DDL for hybrid dense + sparse + full-text chunk storage.
pub fn schema_sql(dim: usize, vocab_size: u32) -> String {
    format!(
        "CREATE EXTENSION IF NOT EXISTS vector;\n\
         CREATE TABLE IF NOT EXISTS document_chunks (\n\
         \x20 doc_id TEXT NOT NULL,\n\
         \x20 chunk_index INT NOT NULL,\n\
         \x20 start_byte INT NOT NULL,\n\
         \x20 end_byte INT NOT NULL,\n\
         \x20 content TEXT NOT NULL,\n\
         \x20 embedding vector({dim}) NOT NULL,\n\
         \x20 sparse_terms sparsevec({vocab_size}) NOT NULL,\n\
         \x20 fts tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,\n\
         \x20 PRIMARY KEY (doc_id, chunk_index)\n\
         );\n\
         CREATE INDEX IF NOT EXISTS document_chunks_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops);\n\
         CREATE INDEX IF NOT EXISTS document_chunks_sparse_hnsw ON document_chunks USING hnsw (sparse_terms sparsevec_ip_ops);\n\
         CREATE INDEX IF NOT EXISTS document_chunks_fts ON document_chunks USING gin (fts);\n"
    )
}

/// Reciprocal Rank Fusion hybrid search SQL combining dense cosine distance
/// (`$1::vector`), SPLADE sparse inner product (`$2::sparsevec`), and full-text
/// query (`$3::text`).
pub fn hybrid_query_sql() -> &'static str {
    "WITH dense AS (\n\
       SELECT doc_id, chunk_index, ROW_NUMBER() OVER (ORDER BY embedding <=> $1::vector) AS r\n\
       FROM document_chunks ORDER BY embedding <=> $1::vector LIMIT 40\n\
     ), sparse AS (\n\
       SELECT doc_id, chunk_index, ROW_NUMBER() OVER (ORDER BY sparse_terms <#> $2::sparsevec) AS r\n\
       FROM document_chunks ORDER BY sparse_terms <#> $2::sparsevec LIMIT 40\n\
     ), lexical AS (\n\
       SELECT doc_id, chunk_index, ROW_NUMBER() OVER (ORDER BY ts_rank(fts, plainto_tsquery('english', $3::text)) DESC) AS r\n\
       FROM document_chunks WHERE fts @@ plainto_tsquery('english', $3::text) ORDER BY r LIMIT 40\n\
     )\n\
     SELECT c.doc_id, c.chunk_index, c.start_byte, c.end_byte, c.content,\n\
            COALESCE(1.0 / (60 + d.r), 0) + COALESCE(1.0 / (60 + s.r), 0) + COALESCE(1.0 / (60 + l.r), 0) AS rrf\n\
     FROM document_chunks c\n\
     LEFT JOIN dense d USING (doc_id, chunk_index)\n\
     LEFT JOIN sparse s USING (doc_id, chunk_index)\n\
     LEFT JOIN lexical l USING (doc_id, chunk_index)\n\
     WHERE d.r IS NOT NULL OR s.r IS NOT NULL OR l.r IS NOT NULL\n\
     ORDER BY rrf DESC LIMIT 10;\n"
}
