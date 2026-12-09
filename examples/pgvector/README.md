# PostgreSQL `pgvector` hybrid RAG recipe

This example runs TurboEmbed's dynamic-programming chunker (`turbo-chunker`) and single-pass range vectors (`turbo-analysis-embed::ChunkVectors`) over a document, computes lexical sparse weights per chunk, and emits:

- PostgreSQL DDL using `vector(N)` and `sparsevec(V)` with an HNSW index,
- SQL `INSERT ... ON CONFLICT DO UPDATE` statements with exact source byte offsets,
- A Reciprocal Rank Fusion (RRF) hybrid query combining dense cosine distance (`<=>`), sparse inner product (`<#>`), and full-text `ts_rank`.

## Local smoke test (no Postgres required)

```sh
cargo test -p turbo-example-pgvector
```

The smoke test runs against `testdata/tiny-bert-bundle` on CPU and verifies chunk offsets, L2-normalized dense vectors, `pgvector` literal formatting (`[v0,v1,...]` and `{idx:weight,...}/vocab`), and the generated SQL.
