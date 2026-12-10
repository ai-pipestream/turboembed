# OpenSearch hybrid search + `RerankAndHighlight` recipe

This example embeds each document directly as a whole-passage dense vector (`turbo-analysis-embed::VectorAnnotator`), computes learned SPLADE sparse terms (`turbo-analysis-embed::SparseAnnotator`), and projects documents into OpenSearch hybrid search payloads combining:

- `text` for BM25 lexical scoring,
- `rank_features` for SPLADE sparse term weights (keyed with `format_compact_token_key`),
- `knn_vector` for TurboEmbed dense vectors,

paired with a real `turbo.result.v1.AnalysisService/RerankAndHighlight` gRPC call against `turbo-kserve` for second-stage cross-encoder reranking and highlight extraction.

## Local smoke test (no OpenSearch cluster required)

```sh
cargo test -p turbo-example-opensearch
```

The smoke test builds a scratch SPLADE+embed bundle and a real `PAIR_BERT` rerank bundle from `testdata/tiny-bert-bundle` and `testdata/tiny-rerank-reference`, validates the OpenSearch index mapping, `_bulk` NDJSON payload, and hybrid query JSON, starts an in-process `turbo-kserve` server with both bundles loaded, calls `AnalysisService/RerankAndHighlight`, and verifies the returned candidate `doc_id`s and UTF-8 highlight spans against the candidate texts.

## Running against a live OpenSearch cluster

Send the generated mapping, `_bulk` NDJSON, and hybrid query payloads to OpenSearch with `curl`:

```sh
export OPENSEARCH_URL=http://127.0.0.1:9200
curl -sS -X PUT "$OPENSEARCH_URL/docs" -H 'content-type: application/json' -d @mapping.json
curl -sS -X POST "$OPENSEARCH_URL/_bulk" -H 'content-type: application/x-ndjson' --data-binary @bulk.ndjson
curl -sS -X POST "$OPENSEARCH_URL/docs/_search" -H 'content-type: application/json' -d @query.json
```
