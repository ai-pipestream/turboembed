use std::path::PathBuf;

use turbo_example_pgvector::{
    chunk_and_embed, format_sparsevec, format_vector, hybrid_query_sql, pipeline, schema_sql,
};

fn bundle() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

#[test]
fn pgvector_chunk_embed_and_sql_smoke() {
    let text = "TurboEmbed runs bidirectional text encoders as native code with no Python runtime. \
                Single-pass range pooling produces one vector per chunk from one encoder forward pass. \
                Hybrid retrieval combines dense cosine similarity with sparse lexical term weights in PostgreSQL.";
    let analyzer = pipeline(&bundle()).unwrap();
    let rows = chunk_and_embed(&analyzer, "doc-1", text, 30_522).unwrap();
    assert!(!rows.is_empty());
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.doc_id, "doc-1");
        assert_eq!(row.chunk_index, i);
        assert_eq!(&text[row.start_byte as usize..row.end_byte as usize], row.text);
        assert_eq!(row.dense.len(), 32);
        let norm: f32 = row.dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "chunk {i} vector not unit normalized: {norm}");
        assert!(!row.sparse.is_empty());
        assert!(row.sparse.windows(2).all(|w| w[0].0 < w[1].0));
        let vec_lit = format_vector(&row.dense);
        assert!(vec_lit.starts_with('[') && vec_lit.ends_with(']'));
        let sp_lit = format_sparsevec(&row.sparse, row.vocab_size);
        assert!(sp_lit.starts_with('{') && sp_lit.ends_with("/30522"));
    }
    let ddl = schema_sql(32, 30_522);
    assert!(ddl.contains("vector(32)") && ddl.contains("sparsevec(30522)"));
    assert!(hybrid_query_sql().contains("embedding <=> $1"));
    assert!(hybrid_query_sql().contains("sparse_terms <#> $2"));
}
