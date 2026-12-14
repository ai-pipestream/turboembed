# LangChain4j integration (`turboembed-langchain4j`)

This module implements LangChain4j's `EmbeddingModel`, `ScoringModel`, and
`DocumentSplitter` interfaces over both in-process `libturbo` (through
`turboembed-api` + JNI or Panama) and remote `turbo-kserve` (through
`turboembed-grpc`).

## Components

- `TurboEmbedEmbeddingModel`: implements `EmbeddingModel` (`embedAll`,
  `dimension`) and provides `embedDocument(Document, DocumentSplitter)` for
  document splitting and batched embedding. Calls larger than the model's
  `max_batch` (`session.sessionMaxBatch()` in-process, or `ModelMetadata`
  `session_info.max_batch` / `model_info.max_batch` or explicit `maxBatch` on
  `remote(...)`) are split into bounded batches in input order with
  `input_tokens` summed into `TokenUsage`. On remote models, a non-null
  `dimension` is sent as `output_dim` and checked against the returned
  `vectors` tensor width.
- `TurboEmbedScoringModel`: implements `ScoringModel` (`scoreAll`) for
  cross-encoder passage reranking, splitting passage lists past `max_batch`
  into bounded batches in input order.
- `TurboEmbedDocumentSplitter`: implements `DocumentSplitter` using either
  remote `AnalyzeDocumentProgressive` (structure, rule sentences, subwords,
  structural boundaries, then `turbo:chunker`, with UTF-16 offsets). The
  remote splitter returns the chunker's level-0 cuts. An in-process
  `TurboAnalyzer` sentence-boundary packer is the other path; its
  `maxChunkChars` is a packing target, so one sentence longer than it stays
  a single chunk. Both preserve document metadata and add `chunk_index`,
  `chunk_start`, and `chunk_end` (UTF-16 offsets).

In process, both models cut runs at the session's own
`sessionMaxBatch()`, and a non-positive read of it refuses when the model
is created. For both remote models, when no explicit `maxBatch` is given
the limit is read from `ModelMetadata` on the first call of more than one input and
kept; a single input never costs a `ModelMetadata` RPC. If the server
states no limit, because `ModelMetadata` is `UNIMPLEMENTED` or because
neither property is present, the client refuses the multi-input call
locally with an `IllegalStateException` and sends no `ModelInfer`.
Nothing is cached, so a later call can succeed once the server states a
limit. If a run meets a capacity refusal (`OUT_OF_RANGE` carrying
`TURBO_E_CAPACITY`) and the limit came from the server, the client
forgets the cached limit, reads `ModelMetadata` once more, and retries
that run cut to the new limit. A second capacity refusal after that
re-read reaches the caller. An explicit `maxBatch` is never re-read and
never retried.

## Testing

Build `libturbo` first, then run the Gradle tests from `clients/`:

```sh
cargo build -p turbo --locked
cd clients
./gradlew :turboembed-langchain4j:test
```
