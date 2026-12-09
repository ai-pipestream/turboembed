//! DP chunking + single-pass chunk vectors + lexical sparse weights formatted
//! for PostgreSQL `pgvector` (`vector` + `sparsevec` + `tsvector` hybrid RRF).

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use turbo_analysis::{Analyzer, Document, Layer, ViewId};
use turbo_analysis_embed::{
    ChunkVectors, EncoderOptions, SentenceVectors, SubwordAnnotator, VectorAnnotator, VectorOptions,
};
use turbo_analysis_layers::{Chunks, Tokens, Vectors};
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
    /// Sorted `(1-based pgvector sparsevec index, weight)` pairs.
    pub sparse: Vec<(u32, f32)>,
    pub vocab_size: u32,
}

/// Builds an in-process TurboEmbed pipeline: sentences, tokens, subwords,
/// sentence vectors, semantic drift boundaries, DP chunker, and single-pass
/// chunk vectors.
pub fn pipeline(bundle: &Path) -> Result<Analyzer, String> {
    let options = VectorOptions {
        encoder: EncoderOptions { max_seq: 64, ..EncoderOptions::default() },
        ..VectorOptions::default()
    };
    let vectors = Arc::new(VectorAnnotator::open(bundle, &options).map_err(|e| e.to_string())?);
    let drift = Drift { window: NonZeroU32::new(2).expect("non-zero"), ..Drift::default() };
    Analyzer::builder()
        .add(turbo_sentdetect::RuleSentenceDetector::new("en"))
        .add(turbo_tokenize::SimpleTokenizer::default())
        .add(SubwordAnnotator::open(bundle).map_err(|e| e.to_string())?)
        .add(SentenceVectors(Arc::clone(&vectors)))
        .add(DriftBoundaries { drift })
        .add(Chunker { budget: BUDGET })
        .add(ChunkVectors(vectors))
        .build()
        .map_err(|e| e.to_string())
}

/// Runs `analyzer` on `text` and returns one [`PgChunkRow`] per chunk.
pub fn chunk_and_embed(
    analyzer: &Analyzer,
    doc_id: &str,
    text: &str,
    vocab_size: u32,
) -> Result<Vec<PgChunkRow>, String> {
    let mut docs = [Document::new(text)];
    analyzer.run(&mut docs).remove(0).map_err(|e| e.to_string())?;
    let [doc] = docs;
    let chunks = doc.get::<Chunks>().ok_or("missing Chunks layer")?;
    let vecs = doc.get::<Vectors<Chunks>>().ok_or("missing Vectors<Chunks> layer")?;
    let tokens = doc.get::<Tokens>().ok_or("missing Tokens layer")?;
    let dim = vecs.dim as usize;
    let mut rows = Vec::with_capacity(chunks.len());
    for (idx, (_, span)) in chunks.spans.iter().enumerate() {
        let dense = vecs.data[idx * dim..(idx + 1) * dim].to_vec();
        let sparse = lexical_sparse(text, tokens, span.start, span.end, vocab_size);
        rows.push(PgChunkRow {
            doc_id: doc_id.to_owned(),
            chunk_index: idx,
            start_byte: span.start,
            end_byte: span.end,
            text: text[span.range()].to_owned(),
            dense,
            sparse,
            vocab_size,
        });
    }
    Ok(rows)
}

/// Computes deterministic log-TF lexical weights mapped to 1-based `sparsevec`
/// indices in `1..=vocab_size`.
fn lexical_sparse(text: &str, tokens: &Tokens, start: u32, end: u32, vocab_size: u32) -> Vec<(u32, f32)> {
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    for (_, sp) in tokens.spans.iter() {
        if sp.start < start || sp.end > end {
            continue;
        }
        let word = text[sp.range()].to_ascii_lowercase();
        if word.len() < 2 || !word.chars().any(char::is_alphanumeric) {
            continue;
        }
        let bucket = (fnv1a(word.as_bytes()) % u64::from(vocab_size)) as u32 + 1;
        *counts.entry(bucket).or_insert(0) += 1;
    }
    counts.into_iter().map(|(id, c)| (id, (1.0 + c as f32).ln())).collect()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Formats a dense vector as a `pgvector` literal: `[0.123456,-0.654321]`.
pub fn format_vector(values: &[f32]) -> String {
    let mut out = String::with_capacity(values.len() * 10 + 2);
    out.push('[');
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        use std::fmt::Write as _;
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
        use std::fmt::Write as _;
        let _ = write!(out, "{idx}:{weight:.4}");
    }
    use std::fmt::Write as _;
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
         CREATE INDEX IF NOT EXISTS document_chunks_fts ON document_chunks USING gin (fts);\n"
    )
}

/// Reciprocal Rank Fusion hybrid search SQL combining dense cosine distance
/// (`$1::vector`), sparse inner product (`$2::sparsevec`), and full-text query
/// (`$3::text`).
pub fn hybrid_query_sql() -> &'static str {
    "WITH dense AS (\n\
       SELECT doc_id, chunk_index, ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS r\n\
       FROM document_chunks ORDER BY embedding <=> $1 LIMIT 40\n\
     ), sparse AS (\n\
       SELECT doc_id, chunk_index, ROW_NUMBER() OVER (ORDER BY sparse_terms <#> $2) AS r\n\
       FROM document_chunks ORDER BY sparse_terms <#> $2 LIMIT 40\n\
     ), lexical AS (\n\
       SELECT doc_id, chunk_index, ROW_NUMBER() OVER (ORDER BY ts_rank(fts, plainto_tsquery('english', $3)) DESC) AS r\n\
       FROM document_chunks WHERE fts @@ plainto_tsquery('english', $3) LIMIT 40\n\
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

/// Ensures the source view is preserved on the analyzed document.
pub fn source_view() -> ViewId {
    ViewId::SOURCE
}
