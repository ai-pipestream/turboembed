# OpenSearch hybrid search + `RerankAndHighlight` recipe

This example projects analyzed documents into OpenSearch hybrid search documents combining:

- `text` for BM25 lexical scoring,
- `rank_features` for sparse term / SPLADE weights,
- `knn_vector` for TurboEmbed dense vectors,

and pairs retrieval with a typed `turbo.result.v1.AnalysisService/RerankAndHighlight` request for second-stage reranking and highlight spans.

## Local smoke test (no OpenSearch cluster required)

```sh
cargo test -p turbo-example-opensearch
```

The smoke test runs against `testdata/tiny-bert-bundle` on CPU, verifies the OpenSearch index mapping, `_bulk` NDJSON payload, and hybrid query JSON, and exercises `turbo-kserve` in-process over gRPC (`Capabilities` + `RoundTripRerankAndHighlight`).
