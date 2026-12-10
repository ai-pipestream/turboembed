# Qdrant dense + quantized sparse hybrid RAG recipe

This example embeds passages with TurboEmbed (`turbo-analysis-embed`), quantizes positive lexical (log-TF subword) term impacts to max-relative `u8` impact buckets (`1..=255`), and emits Qdrant REST API JSON payloads for:

- `PUT /collections/{name}` with named `dense` (`Cosine`) and `sparse` (`modifier: "idf"`) vector spaces,
- `PUT /collections/{name}/points` point upsert batches with exact byte offsets and quantized sparse `(indices, values)`,
- `POST /collections/{name}/points/query` hybrid prefetch + Reciprocal Rank Fusion (RRF).

## Local smoke test (no Qdrant server required)

```sh
cargo test -p turbo-example-qdrant
```

The smoke test runs against `testdata/tiny-bert-bundle` on CPU and validates the generated Qdrant collection, point upsert, and hybrid RRF query JSON payloads.
