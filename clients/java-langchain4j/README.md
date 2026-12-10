# LangChain4j integration (`turboembed-langchain4j`)

This module implements LangChain4j's `EmbeddingModel`, `ScoringModel`, and
`DocumentSplitter` interfaces over both in-process `libturbo` (through
`turboembed-api` + JNI or Panama) and remote `turbo-kserve` (through
`turboembed-grpc`).

## Components

- `TurboEmbedEmbeddingModel`: implements `EmbeddingModel` (`embedAll`,
  `dimension`) and provides `embedDocument(Document, DocumentSplitter)` for
  one-pass document splitting and batched embedding. On remote models, a
  non-null `dimension` is sent as `output_dim` and checked against the
  returned `vectors` tensor width.
- `TurboEmbedScoringModel`: implements `ScoringModel` (`scoreAll`) for
  cross-encoder passage reranking.
- `TurboEmbedDocumentSplitter`: implements `DocumentSplitter` using either
  remote `AnalyzeDocumentProgressive` (structure, rule sentences, subwords,
  structural boundaries, then `turbo:chunker`, with UTF-16 offsets). The
  remote splitter returns the chunker's level-0 cuts. An in-process
  `TurboAnalyzer` sentence-boundary packer is the other path; its
  `maxChunkChars` is a packing target, so one sentence longer than it stays
  a single chunk. Both preserve document metadata and add `chunk_index`,
  `chunk_start`, and `chunk_end` (UTF-16 offsets).

## Testing

Build `libturbo` first, then run the Gradle tests from `clients/`:

```sh
cargo build -p turbo --locked
cd clients
./gradlew :turboembed-langchain4j:test
```
