# PostgreSQL `pgvector` hybrid RAG recipe

This example runs TurboEmbed's dynamic-programming chunker (`turbo-chunker`), single-pass range vectors (`turbo-analysis-embed::ChunkVectors`), and learned SPLADE sparse terms (`turbo-analysis-embed::SparseAnnotator`) over a document and query, and emits:

- PostgreSQL DDL using `vector(N)` and `sparsevec(V)` with dense (`vector_cosine_ops`) and sparse (`sparsevec_ip_ops`) HNSW indexes plus a full-text GIN index (`schema_sql`),
- Per-chunk dense vectors and 1-based SPLADE `sparsevec` literals (`PgPipeline::chunk_and_embed`, `format_vector`, `format_sparsevec`),
- Query-side SPLADE sparse vectors in the same vocabulary (`PgPipeline::encode_query_sparse`),
- A Reciprocal Rank Fusion (RRF) hybrid query combining dense cosine distance (`<=>`), SPLADE sparse inner product (`<#>`), and full-text `ts_rank` (`hybrid_query_sql`).

## Local smoke test (no Postgres required)

```sh
cargo test -p turbo-example-pgvector
```

The smoke tests attach a deterministic MLM head to `testdata/tiny-bert-bundle` in a scratch directory, run `PgPipeline` on CPU, verify chunk offsets, L2-normalized dense vectors, SPLADE `sparsevec` formatting, and confirm that `encode_query_sparse` lands in the same 1-based vocabulary buckets as the matching chunk.

## Running against a live PostgreSQL server

Apply the generated DDL and run the parameterized hybrid RRF query against a PostgreSQL instance with the `vector` extension installed:

```sh
export PGHOST=127.0.0.1
export PGDATABASE=rag
psql -f schema.sql
{ printf 'PREPARE hybrid_rrf AS\n'; cat query.sql; printf "EXECUTE hybrid_rrf(:'dense', :'sparse', :'query');\n"; } \
  | psql -v dense='[...]' -v sparse='{101:0.42}/30522' -v query='hybrid retrieval' -f -
```
