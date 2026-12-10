# Qdrant dense + quantized sparse hybrid RAG recipe

This example embeds passages with TurboEmbed (`turbo-analysis-embed`), quantizes positive lexical (log-TF subword) term impacts to max-relative `u8` impact buckets (`1..=255`), and emits Qdrant REST API JSON payloads for:

- `PUT /collections/{name}` with a `dense` vector (`Cosine`) and a sparse vector named `splade` (`modifier: "idf"`),
- `PUT /collections/{name}/points` point upsert batches with a point id, the dense vector, quantized sparse `(indices, values)` on `splade`, and the passage text,
- `POST /collections/{name}/points/query` hybrid prefetch + Reciprocal Rank Fusion (RRF).

## Local smoke test (no Qdrant server required)

```sh
cargo test -p turbo-example-qdrant
```

The smoke test runs against `testdata/tiny-bert-bundle` on CPU and validates the generated Qdrant collection, point upsert, and hybrid RRF query JSON payloads.
