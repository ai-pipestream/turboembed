# Qdrant dense + calibrated SPLADE hybrid RAG recipe

This example embeds each passage directly as a whole-passage dense vector (`turbo-analysis-embed::VectorAnnotator`), computes learned SPLADE sparse terms (`turbo-analysis-embed::SparseAnnotator`), calibrates an 8-bit `ImpactQuantizer` (`ImpactBits::U8`) over the passage corpus, and emits Qdrant REST API JSON payloads for:

- `PUT /collections/{name}` with a `dense` vector (`Cosine`) and a `splade` sparse vector (`index.datatype: "uint8"`, unmodified dot-product scoring with no `idf` modifier),
- `PUT /collections/{name}/points` point upsert batches with a point id, the dense vector, calibrated `u8` SPLADE `(indices, values)` on `splade`, and the passage text,
- `POST /collections/{name}/points/query` hybrid prefetch + Reciprocal Rank Fusion (RRF) using query vectors encoded with the same calibrated quantizer (`QdrantPipeline::encode_query`).

## Local smoke test (no Qdrant server required)

```sh
cargo test -p turbo-example-qdrant
```

The smoke test attaches a deterministic MLM head to `testdata/tiny-bert-bundle` in a scratch directory, runs `QdrantPipeline` on CPU, and validates the dense vectors, calibrated `u8` SPLADE impacts, and generated Qdrant collection, upsert, and hybrid RRF query JSON payloads.

## Running against a live Qdrant server

Send the generated JSON payloads to a running Qdrant server with `curl`:

```sh
export QDRANT_URL=http://127.0.0.1:6333
curl -sS -X PUT "$QDRANT_URL/collections/docs" -H 'content-type: application/json' -d @collection.json
curl -sS -X PUT "$QDRANT_URL/collections/docs/points" -H 'content-type: application/json' -d @upsert.json
curl -sS -X POST "$QDRANT_URL/collections/docs/points/query" -H 'content-type: application/json' -d @query.json
```
