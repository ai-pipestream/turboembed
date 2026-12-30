# TurboEmbed

TurboEmbed runs text encoder models and the document analysis around
them as native code, with no Python at run time. It is a Rust workspace
that builds four things:

- `libturbo`, a library with a hand-written C API
  (`include/turbo/turbo.h`) that embeds text, reranks passages and
  answers extractive questions on CPUs, NVIDIA GPUs, Intel Arc GPUs,
  Intel NPUs, Apple silicon and Hailo accelerators. Each backend is
  written against the vendor's own low-level interface.
- A document analysis stack: typed annotation layers over exact source
  offsets, normalization, segmentation, structure, syntax and
  morphological analyzers, lexical resources, neural extractors (GLiNER,
  GLiNER2, GLiREL), entity and relation graphs, and a chunker that picks
  chunk boundaries by an exact optimization.
- `turbo-kserve`, a gRPC server that serves bundles over the KServe v2
  Open Inference Protocol and adds analysis, search, model catalog,
  training, vocabulary and health services, and can forward analyzed
  documents to a downstream sink.
- Tools that build and verify model bundles, enforce model and dataset
  licences, measure every backend against vendor reference programs,
  and train and evaluate the classic models.

The embedding library, its backends, precision tiers and design are
described in [docs/embeddings.md](docs/embeddings.md).

## Performance

Every number below is taken from a committed `turbo-bench` receipt under
`benchmarks/` ([docs/benchmarks.md](docs/benchmarks.md)). Reproduce batch
embedding measurements with
`cargo run --release -p turbo-bench -- record --bundle <bundle-dir> --device <backend>`
and single-pass range measurements with
`cargo run --release -p turbo-bench -- ranges --bundle <bundle-dir> --device <backend>`.

### Batch embedding (`sentence-transformers/all-MiniLM-L6-v2`, 32 mixed rows, max seq 256, 1,353 live tokens)

| Hardware | Backend / dtype | TurboEmbed p50 (p99) | Throughput | Reference on same rows | Min cosine | Receipt |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4080 SUPER | CUDA F16 | 0.556 ms (0.676 ms) | 57,202 rows/s | TEI 1.8.3 F16: 2.428 ms (12,831 rows/s); TensorRT 11.2.1 F16: 2.264 ms (13,941 rows/s) | 0.999994 | [rtx4080super](benchmarks/records/rtx4080super.cuda.embed.fastest.all-minilm-l6-v2-0f17adc4.4f703b073aec.json) (`4f703b073aec`) |
| Intel Arc Pro B70 | Level Zero F16 | 0.858 ms (0.994 ms) | 37,006 rows/s | OpenVINO 2026.4.0 GPU: 4.44 ms (6,576 rows/s) | 0.999999 | [b70](benchmarks/records/b70.levelzero.embed.fastest.all-minilm-l6-v2-0f17adc4.63c64065f42f.json) (`63c64065f42f`) |
| Apple M2 | Metal F16 | 18.51 ms (21.10 ms) | 1,707 rows/s | TEI 1.8.3 F16: 657.48 ms (38.7 rows/s) | 1.000000 | [m2](benchmarks/records/m2.metal.embed.fastest.all-minilm-l6-v2-3c305237.ca4c817ffc18.json) (`ca4c817ffc18`) |
| AMD Ryzen 9 9950X (16 threads) | CPU F32 | 18.73 ms (19.01 ms) | 1,709 rows/s | TEI 1.9.4 F32 (same 16 CPUs): 146.67 ms (229.6 rows/s) | 1.000000 | [x86-64](benchmarks/records/x86-64-4d6f19dd.cpu.embed.model.all-minilm-l6-v2-0f17adc4.9048085a78b8.json) (`9048085a78b8`) |

References are not like-for-like timings: TEI figures are end-to-end HTTP round trips (POST /embed including serialization), TensorRT/OpenVINO figures are padded-batch kernel timings over 8,192 padded tokens where TurboEmbed computes 1,353 packed live tokens, and TurboEmbed figures are in-process library calls. Throughput is mean-walled (rows × iterations / total time), shown beside p50 latency.

### Single-pass chunk vectors (`turbo_embed_write_ranges` vs separate chunk-then-embed, `all-MiniLM-L6-v2`)

| Hardware | Shape | Single-pass ranges p50 | Separate chunk rows p50 | Speedup | Chunk min cosine | Receipt |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4080 SUPER (CUDA F16) | 32 x 256 -> 4 x 64-token chunks | 1.603 ms | 1.870 ms | 1.17x | 0.69 | [rtx4080super ranges](benchmarks/ranges/rtx4080super.cuda.ranges.fastest.all-minilm-l6-v2-0f17adc4.0dbcc9b44977.json) (`0dbcc9b44977`) |
| Intel Arc Pro B70 (Level Zero F16) | 32 x 256 -> 4 x 64-token chunks | 3.277 ms | 3.693 ms | 1.13x | 0.69 | [b70 ranges](benchmarks/ranges/b70.levelzero.ranges.fastest.all-minilm-l6-v2-0f17adc4.68eda0efc041.json) (`68eda0efc041`) |
| Intel AI Boost (NPU F16) | 1 x 128 -> 2 x 64-token chunks | 3.918 ms | 7.774 ms | 1.98x | 0.79 | [arl-npu ranges](benchmarks/ranges/arl-npu.npu.ranges.fastest.all-minilm-l6-v2-da08a0f9.db0514120b6a.json) (`db0514120b6a`) |
| Hailo-10H (INT8) | 32 x 128 -> 2 x 64-token chunks | 42.27 ms | 68.46 ms | 1.62x | 0.76 | [hailo10h ranges](benchmarks/ranges/hailo10h.hailo.ranges.fastest.all-minilm-l6-v2-e57c4f36.89e6a6ae0150.json) (`89e6a6ae0150`) |

Range chunk vectors are pooled from the full-row forward pass and differ from standalone chunk embeddings (min cosine shown); the speedup is for range-pooled vectors, not identical outputs. Whole-row ranges match exactly (`whole_row_max_abs_diff: 0.0` in the receipts). The B70 ranges row has extreme outliers (p99 47.2 ms, mean 10.8 ms against the 3.28 ms p50); see its receipt.

## Runnable examples

Examples under `examples/` (the vector-store recipes are payload-generation
smoke tests against `testdata/tiny-bert-bundle` with no external credentials
and no live server; see each README):

- [examples/docling](examples/docling/Cargo.toml): docling JSON to DP chunks, vectors, entities and exact offsets ([docs/integration.md](docs/integration.md))
- [examples/pgvector](examples/pgvector/README.md): DP chunking, single-pass range vectors and SPLADE sparse terms (`SparseAnnotator`) for PostgreSQL `pgvector` hybrid RRF
- [examples/qdrant](examples/qdrant/README.md): direct passage dense vectors and calibrated `u8`-quantized SPLADE sparse impacts (`SparseAnnotator` + `ImpactQuantizer`) for Qdrant hybrid prefetch + RRF
- [examples/opensearch](examples/opensearch/README.md): BM25 + SPLADE `rank_features` + `knn_vector` hybrid projection paired with a live in-process `turbo-kserve` `RerankAndHighlight` gRPC call
- [examples/manual](examples/manual/README.md): each Run button of the [manual](manual/SUMMARY.md) as a Rust program that makes the same gRPC call against a running `turbo-kserve`

## Scope and non-goals

TurboEmbed serves encoder-side workloads: dense embeddings
(`TURBO_TASK_EMBED`), sparse terms (SPLADE), per-token vectors, passage
reranking (`TURBO_TASK_RERANK`), extractive question answering
(`TURBO_TASK_EXTRACTIVE_QA`), and the document analysis and NLP layers.

Autoregressive text generation and chat completions are out of scope.
Generation requires a KV cache manager, sampling, long-lived streaming
sessions and continuous batching that do not fit a sealed
bidirectional-encoder runtime. Image and audio endpoints are not served
either while multimodal encoder and audio directions remain separate
research tracks. In a retrieval-augmented stack, pair a dedicated
generation server for answers with TurboEmbed for retrieval, reranking,
extraction and document analysis.

Revisit rule: this boundary would only be reopened for a dedicated
bidirectional-to-decoder family, such as small sequence-to-sequence
models for query rewriting or structured extraction.

## Inference library

The C API has three tasks:

| Task | Input | Output | Page |
|---|---|---|---|
| `TURBO_TASK_EMBED` | text or token ids | one pooled vector per row, or one per token range | [embeddings.md](docs/embeddings.md) |
| `TURBO_TASK_RERANK` | query and passage pairs | one relevance logit per pair | [reranking.md](docs/reranking.md) |
| `TURBO_TASK_EXTRACTIVE_QA` | question and context windows | start and end logits, with abstention | [extractive-qa.md](docs/extractive-qa.md) |

A caller creates a runtime, loads a bundle, opens a session with
options (pooling MEAN, CLS or LAST; normalization; truncation; query or
document prompt; precision tier; autotune), writes inputs and reads the
result. `turbo_embed_write_ranges` pools one vector per token range from
a single encoder pass, which is how per-sentence and per-chunk vectors
come from one run over a document. Buffers can be imported from and
exported to native device handles (CUDA pointers, OpenCL `cl_mem`,
Level Zero USM, `MTLBuffer`, dmabuf file descriptors), so vectors can
stay on the device. Every result reports where each stage ran, the
bytes that crossed to the device and back, and the allocations made in
the run.

The tokenizer is exposed through the same header (`encode`,
`encode_pair`, `encode_spans`, `decode`, `count`). WordPiece, Unigram,
byte-level BPE (GPT-2, Llama 3, Qwen2 and GPT-OSS pre-tokenizer patterns) and
SentencePiece `.model` files are implemented in the library and checked
against reference token ids ([tokenizer.md](docs/tokenizer.md)).

Model families: BERT and RoBERTa encoders (XLM-R position offsets
included), SaT sentence segmentation encoders with lookahead attention,
and static Model2Vec style models, whose output is checked bit for bit
against Model2Vec in CI ([static.md](docs/static.md)). Bundles can
declare Matryoshka output widths. The Rust API of the core adds SPLADE
sparse terms from a masked language model head, per-token vectors
through a linear projection head, classification heads, and a CPU
DeBERTa-v3 encoder for the GLiNER family ([deberta.md](docs/deberta.md)).

## Hardware backends

| Backend | Cargo feature | Hardware | Code | Page |
|---|---|---|---|---|
| CPU | default | any x86-64 or aarch64 CPU | `core/src/cpu` | [cpu.md](docs/cpu.md) |
| CUDA | `cuda`, `cuda-cublas` | NVIDIA GPUs, Jetson Orin | `core/cuda` | [cuda.md](docs/cuda.md) |
| Level Zero GPU | `levelzero`, `levelzero-onednn` | Intel Arc Xe2 (Arc Pro B70) | `core/levelzero` | [levelzero.md](docs/levelzero.md) |
| Intel NPU | `npu` | Core Ultra NPU, OpenVINO IR compiled on the machine | `core/src/npu` | [npu.md](docs/npu.md) |
| Metal | `metal` | Apple silicon | `core/metal` | [metal.md](docs/metal.md) |
| Hailo | `hailo` | Hailo-10H (Raspberry Pi 5), Hailo-8 | `core/hailo` | [hailo.md](docs/hailo.md) |

Each session picks a precision tier: `MODEL` (the model's own
precision, F32 on most backends), `FASTEST` (F16 on CUDA tensor cores,
Intel XMX engines and Metal, INT8 on Hailo) or `EXACT` (F32). Each tier
is held to a cosine bound against the bundle's reference vectors:
0.9999 for F32, 0.999 for F16 and BF16, 0.93 for INT8
([conformance.md](docs/conformance.md)).

`turbo_runtime_capability` reports a status for every device, task and
precision. A cell is SUPPORTED only when a committed benchmark record
under `benchmarks/records/` backs that device class, precision and
model; any other cell that runs is EXPERIMENTAL, and a cell that cannot
run is UNSUPPORTED with a reason. The library does not fall back to
another device on its own. Records are committed for an RTX 4080 Super
and a Jetson Orin (CUDA), an Arc Pro B70, an Arrow Lake NPU, an Apple
M2, a Hailo-8, a Hailo-10H, and x86-64 and aarch64 CPUs.
`turbo_runtime_select` names the fastest device for a task, with a
one-line reason. GEMM and attention kernel choices are measured per
device and shape and cached ([autotune.md](docs/autotune.md)).

## Bundles and the model zoo

A bundle is a directory holding a manifest with hashes, the weights,
the tokenizer, the model's settings and reference vectors.
`turbo-bundle` (`bundle/`) builds one from a recipe: it fetches the
pinned upstream files, runs the conversion and reference pipeline in
pinned containers with no network, writes the manifest, and verifies
the result with the library's own loader. Its commands are `make`,
`fetch`, `reference`, `seal`, `verify`, `distill`, `catalogue`,
`torch-convert`, and converters and verifiers for DeBERTa, GLiNER,
GLiREL and POS tagger checkpoints ([bundle.md](docs/bundle.md),
[setup/bundles.md](docs/setup/bundles.md)).

Recipes in `bundle/recipes/`: embedding encoders all-MiniLM-L6-v2 (with
static and NPU variants), bge-small-en-v1.5 and bge-base-en-v1.5 (with
Hailo variants, and a static bge-base), bge-large-en-v1.5, bge-m3 (512
and 8192 tokens), granite-embedding-30m-english,
granite-embedding-small-english-r2, granite-embedding-97m-multilingual-r2
and nomic-embed-text-v1.5; the token vector model colbertv2 and the sparse
opensearch-neural-sparse-encoding-v1; the rerankers bge-reranker-base
and ms-marco-MiniLM-L6-v2; dslim/bert-base-NER, nli-MiniLM2-L6-H768 and
roberta-base-squad2; the base encoders modernbert-base and
xlm-roberta-base; the GLiNER, GLiNER2 and GLiREL encoders; SaT 1l-sm and
3l; and nine potion static models (`bundle/recipes/potion/`).

`turbo-zoo` (`analysis/zoo`) is an index of models, heads, lexicons,
centroid sets and datasets (`analysis/zoo/index/zoo.json`; an index
can also list sealed encoder bundles, [zoo.md](docs/zoo.md), Model
types), each with
its licence, attribution and training data. Its fetcher refuses an
artifact whose licence class has not been accepted with `turbo-zoo
accept` ([zoo.md](docs/zoo.md), [licences.md](docs/licences.md)).

`turbo-pins` (`analysis/pins`) pins every model a test, evaluation or
record loads by the SHA-256 of its bytes (`analysis/pins/models.txt`,
keys `blobs/sha256/<hex>` as the model store names them), and
counts the zoo index and the score-only reference lists as pins too. A
test that loads a model from a path it is given passes it through
`turbo_pins::require`, which refuses a model that is not pinned; its
tree test fails when a checked-in bundle, a bundle a record names, a
recipe's upstream file or a test that reads a model path lacks a pin.

## Document analysis

Analysis runs over a document model in `analysis/core`. Every
annotation is a typed, columnar layer whose offsets are UTF-8 byte
offsets into a view, and every view maps back to the exact source bytes
through an alignment. Offsets convert to UTF-16 units and code points
for callers in other languages ([analysis.md](docs/analysis.md)).

- **Input and text.** WHATWG decoding of 40 encodings with detection
  and mojibake repair (`analysis/encoding`), a Zstandard decoder
  (`analysis/zstd`), Unicode 18.0 data generated from the UCD
  (`analysis/unicode`), and normalizers that write a new aligned view:
  whitespace, quotes, composition, URL placeholders, dehyphenation, plus
  a text quality annotator ([normalizers.md](docs/normalizers.md),
  [text-quality.md](docs/text-quality.md)).
- **Structure.** Sections, headings, paragraphs, lists, tables, code
  and quotes from plain text, Markdown and HTML (`analysis/structure`),
  table and key/value field extraction, and projection of structure
  across normalized views ([tables.md](docs/tables.md),
  [structure-projection.md](docs/structure-projection.md)).
- **Segmentation.** Rule-based and abbreviation-aware sentence detection,
  newline and paragraph detection, SaT neural sentence boundaries on the
  library's encoder (`analysis/sat`), whitespace and rule word
  tokenizers, UAX #29 word boundaries, a MeCab style lattice tokenizer
  with prebuilt dictionaries, and Chinese unigram segmentation
  ([segmentation.md](docs/segmentation.md)).
- **Language.** Native character n-gram language identification and
  per-span language and script detection for mixed-language text
  ([langdetect.md](docs/langdetect.md)).
- **Syntax, morphology and lexical resources.** POS tagging,
  lemmatization, dependency parsing, named-entity recognition (CRF,
  dictionary, pattern and neural), document categorization, coreference,
  stemmers (Porter, Snowball, light), stopwords in 11 languages,
  Hunspell, Morfologik, WordNet and glossaries
  ([analysis.md](docs/analysis.md)).
- **Numbers, dates and entities.** A rule grammar for numbers, units,
  money, dates, times, durations and sets; money with ECB rates,
  quantities and temporal expressions; a gazetteer with Natural Earth
  places; PII scanners; Schwartz-Hearst abbreviations; and a token
  pattern matcher in the style of spaCy's Matcher, PhraseMatcher and
  SpanRuler ([grammar.md](docs/grammar.md), [money.md](docs/money.md),
  [quantities.md](docs/quantities.md), [temporal.md](docs/temporal.md),
  [pii.md](docs/pii.md)).
- **Neural extraction.** Transformer token classification NER on every
  encoder backend ([namefind-dl.md](docs/namefind-dl.md)), GLiNER
  zero-shot NER ([gliner.md](docs/gliner.md)), GLiNER2 schema extraction
  in one encoder pass ([schema-extract.md](docs/schema-extract.md)),
  GLiREL and GLiNER2 relations, dependency-path relation patterns,
  predicate-argument events and modality (negation, factuality,
  deontic) ([relation.md](docs/relation.md), [events.md](docs/events.md),
  [modality.md](docs/modality.md)).
- **Documents as graphs.** Entity linking against pluggable knowledge
  bases, consolidation into one entity record per document, entity
  salience, quotation attribution, discourse units with rhetorical
  relations and NLI claim links
  ([entity-graph.md](docs/entity-graph.md),
  [entity-salience.md](docs/entity-salience.md),
  [coref.md](docs/coref.md), [discourse.md](docs/discourse.md)).
- **Classification.** Maxent, SVM, multilabel and zero-shot document
  categorization, sentiment, dense classifiers trained on embeddings,
  and calibration with split conformal prediction
  ([doccat.md](docs/doccat.md), [sentiment.md](docs/sentiment.md),
  [dense-classifier.md](docs/dense-classifier.md),
  [calibration.md](docs/calibration.md)).
- **Embeddings as analysis steps.** Subword pieces with exact spans,
  sentence and chunk vectors from one encoder pass, sparse terms,
  reranking, QA and role-aware routing between loaded models
  (`analysis/embed`, [model-routing.md](docs/model-routing.md)).
- **Keywords and grouping.** YAKE and TextRank keywords
  ([keywords.md](docs/keywords.md)), near-duplicate grouping, version
  links and boilerplate detection (`analysis/group`).

## Chunking, search and vector storage

`turbo-chunker` (`analysis/chunker`) chooses chunk boundaries the way TeX
chooses line breaks: it scores every candidate boundary from signal
layers (structure, topic shift, coreference, discourse) as integer
costs and finds the cheapest segmentation by dynamic programming, so
the same document gives the same chunks on every machine
([chunker-cut-identity.md](docs/chunker-cut-identity.md),
[chunker-text-signals.md](docs/chunker-text-signals.md),
[chunker-size-weight.md](docs/chunker-size-weight.md)). It also holds
the BM25 posting index.

`turbo-vector-index` (`analysis/vector-index`) is an exact in-memory
vector index with SIMD dot and cosine scoring, optional 2 to 4 bit
TurboQuant storage through the `turbovec` crate
([turboquant.md](docs/turboquant.md)), and MaxSim scoring for token
vectors. `turbo-query` analyzes short queries into terms and filters
(temporal, money, quantity, place, entity). `turbo-eval` measures
retrieval quality and gates it, including a SPLATE harness
([splate.md](docs/splate.md)).

## gRPC server

`turbo-kserve` (`server/`) loads bundles from `--model` flags and serves
these services on one port ([grpc.md](docs/grpc.md),
[grpc-quickstart.md](docs/grpc-quickstart.md)):

| Service | Proto | What it does |
|---|---|---|
| `inference.GRPCInferenceService` | `server/proto/open_inference_grpc.proto` | KServe v2 Open Inference Protocol: embed, rerank and extractive QA through `ModelInfer` ([kserve.md](docs/kserve.md)) |
| `turbo.result.v1.AnalysisService` | `server/proto/turbo_analysis.proto` | capabilities, bundle load and unload, `AnalyzeStream` (bidirectional bulk analysis with per-document answers, micro-batching and backpressure), `AnalyzeDocumentProgressive`, document graph and window inspection, chunk projection, and output formats (CoNLL-U, brat, TSV, CSV, Markdown, JSON-LD, WARC) ([grpc-analysis.md](docs/grpc-analysis.md), [grpc-inspect.md](docs/grpc-inspect.md)) |
| `turbo.search.v1.TurboSearchService` | `server/proto/turbo_search.proto` | in-memory indexes fed by a stream, hybrid search over BM25, dense, TurboQuant, SPLADE sparse and token MaxSim providers with score or reciprocal rank fusion, parent expansion and cross-encoder reranking, persist and seal, reindex, aliases and collections ([grpc-search.md](docs/grpc-search.md)) |
| `turbo.training.v1.TurboCatalogService` | `server/proto/turbo_training.proto` | the model zoo catalog, installed models, licence acceptance and streamed installs ([grpc-catalog.md](docs/grpc-catalog.md)) |
| `turbo.training.v1.TurboTrainingService` | `server/proto/turbo_training.proto` | static models distilled from a served encoder and served once sealed, and classical components trained from streamed samples ([grpc-training.md](docs/grpc-training.md)) |
| `turbo.vocabulary.v1.TurboVocabularyService` | `server/proto/turbo_vocabulary.proto` | dictionary import, corpus vocabulary learning and download ([grpc-vocabulary.md](docs/grpc-vocabulary.md)) |
| `turbo.ontology.v1.TurboOntologyTrainerService` | `server/proto/turbo_ontology.proto` | vocabulary evidence captured from analyzed documents, and SKOS ontology revisions with concept embeddings trained over it ([entity-graph.md](docs/entity-graph.md)) |
| `grpc.health.v1.Health` | `server/proto/health.proto` | standard gRPC health checks |

With `--sink-endpoint`, the server is a client of
`turbo.sink.v1.TurboSinkService` (`server/proto/turbo_sink.proto`): it
streams every document an analysis stream completes to the sink at that
address through a bounded queue (`--sink-queue-items`,
`--sink-queue-bytes`), with `--sink-documents` the complete graph of
every progressive analysis too, and with `--sink-typed-offsets` each
graph's typed projection. With `--ontology-trainer-sink` the server
serves that sink itself and captures vocabulary evidence from what
arrives. The `turbo-kserve` library serves it for programs that embed the
server and want to accept documents themselves
([grpc-sink.md](docs/grpc-sink.md)).

Calls that change server state (bundle loading and unloading, index
persistence, vocabulary writes, catalog licence acceptance and model
installs, training) need `--admin`. The server speaks plaintext gRPC
unless it is given `--tls-cert` and `--tls-key`, and adding
`--tls-client-ca` requires client certificates (mutual TLS). It has no
other authentication, so a plaintext listener belongs behind a trusted
network boundary. PII values (tokens, ciphertexts, clear text) are withheld
by default; releasing them identifies the calling service by its mutual
TLS client certificate and records an audit event first
([grpc-analysis.md](docs/grpc-analysis.md), PII value release).
`--metrics-listen` serves Prometheus and OpenMetrics metrics on a
separate plaintext listener ([metrics.md](docs/metrics.md)).
`--http-listen` answers OpenAI-style `POST /v1/embeddings` and
`GET /v1/models`, Cohere-style `POST /v1/rerank` and `POST /v1/chunks`
for outside callers that cannot speak gRPC, each route
an adapter over a gRPC call under the same TLS and bearer tokens
([http-json.md](docs/http-json.md)). It is off by default, and services
inside the system call gRPC.

The workbench is a small web page and a Connect protocol bridge,
protobuf only, for trying embeddings, precision tiers and analysis from
a browser ([demo.md](docs/demo.md)). The server serves it itself on a
second port when asked:

```
turbo-kserve --listen 127.0.0.1:8081 --model bundle=/models/bge-small-en-v1.5,device=cpu,sessions=2 \
    --workbench-listen 127.0.0.1:8080
```

then open `http://127.0.0.1:8080`. `turbo-kserve-demo` (`demo/`) is the
same page as a binary of its own, in front of a server running
elsewhere.

## Training and evaluation

`turbo-train`, `turbo-train-components` and `turbo-train-recipes`
(`analysis/train*`) train maxent (GIS, quasi-Newton, perceptron), naive
Bayes, liblinear and CRF models, and reproduce models from permissive
data such as MASC and Universal Dependencies with accuracy gates.
`turbo-bpe-trainer` trains byte-level BPE and other tokenizers
([bpe-trainer.md](docs/bpe-trainer.md)). `turbo-fuzz` runs property and
differential fuzzing across the analysis and numeric crates.

`turbo-bench` (`bench/`) measures the library through its C API against
pinned reference programs (Hugging Face TEI, TensorRT, OpenVINO,
HailoRT, MLX) and writes the records that capability reports cite
([benchmarks.md](docs/benchmarks.md)). The records under
`benchmarks/records/` cover embedding on every backend, plus range,
POS, tagging and throughput.

## Quick start

Build the library and run the C example on the CPU against the small
test bundle in `testdata/`:

```sh
cargo build --release -p turbo                    # add --features cuda, levelzero, npu, metal or hailo
cc -std=c11 -I include docs/setup/embed.c -L target/release -lturbo \
    -Wl,-rpath,$PWD/target/release -o embed
./embed testdata/tiny-bert-bundle cpu model
```

Build a bundle and serve it over gRPC. A potion static model needs no
container; the transformer recipes run their reference pipeline in
Docker and need the reference image built first
([setup/bundles.md](docs/setup/bundles.md)):

```sh
cargo run --release -p turbo-bundle -- make \
    minishlab/potion-base-8M upstream/potion-base-8M bundles/potion-base-8M
cargo build --release -p turbo-kserve             # add --features cuda for CUDA
```

Start the server. It prints `turbo-kserve: ready` once the bundle is
loaded:

```sh
target/release/turbo-kserve --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2
```

In a second terminal, query the served bundle with
[grpcurl](https://github.com/fullstorydev/grpcurl) (gRPC server
reflection is enabled, so no `-proto` flag is needed):

```sh
grpcurl -plaintext 127.0.0.1:8081 list
grpcurl -plaintext -d '{"model_name": "potion-base-8M",
     "inputs": [{"name": "texts", "datatype": "BYTES", "shape": [2],
                 "contents": {"bytes_contents": ["aGVsbG8=", "d29ybGQ="]}}]}' \
    127.0.0.1:8081 inference.GRPCInferenceService/ModelInfer
```

For `AnalyzeDocumentProgressive`, `AnalyzeStream`, and Python client calls against that running server, follow [docs/grpc-quickstart.md](docs/grpc-quickstart.md).

To use the prebuilt library and server, follow the
[Linux and macOS archive guide](docs/setup/release-archive.md) or the
[Windows x86_64 ZIP guide](docs/release.md#what-the-windows-archive-holds).
Both start with the checksum and cover the C example, `ModelInfer` and
chunking. Get the example and test bundle from the matching source tree.
The `grpcurl` examples use reflection and need no local proto files.
To serve Potion without a Rust build, bring a prepared bundle.

`scripts/setup/check.sh` reports what a machine is missing for each
backend, and each backend script installs it with `--install`
([setup/README.md](docs/setup/README.md)).

Run the tests the way CI does, with the core in its own target
directory:

```sh
cargo test --workspace --exclude turbo
CARGO_TARGET_DIR=target/core cargo test -p turbo
```

These builds carry no debug data, which would make each test program
about ten times larger. To step through one in a debugger, set
`CARGO_PROFILE_DEV_DEBUG=2` for that build.
They optimize the core (`turbo`) alone, whose CPU kernels are about ten
times slower otherwise, and keep its debug assertions and overflow checks.

## Releases

A `v<version>` tag on main builds five binary archives, a proto archive
and generated client stubs, and publishes them as one GitHub release,
each with its SHA-256 sum ([release.md](docs/release.md),
[setup/release-archive.md](docs/setup/release-archive.md)). The release
also carries `SHA256SUMS` over every asset, their signed build
provenance, and `install.sh` and `install.ps1`, which check an archive
against the manifest and, where the GitHub CLI is installed, its
provenance before they unpack it
([setup/verify-downloads.md](docs/setup/verify-downloads.md)):

| Archive | Backends | Contents |
|---|---|---|
| `linux-x86_64.tar.gz` | CPU, CUDA and NPU | `lib/libturbo.so`, `bin/turbo-kserve`, the C headers |
| `macos-arm64.tar.gz` | Metal and CPU | `lib/libturbo.dylib`, `bin/turbo-kserve`, the C headers |
| `linux-aarch64.tar.gz` | CPU | `lib/libturbo.so`, `bin/turbo-kserve`, the C headers |
| `windows-x86_64.zip` | CPU, CUDA and NPU, built with MSVC | `bin/turbo.dll`, `lib/turbo.lib`, `bin/turbo-kserve.exe`, the C headers |
| `android.tar.gz` | CPU | `jniLibs/arm64-v8a/libturbo.so` and `jniLibs/x86_64/libturbo.so` for the JNI binding |
| `turboembed-proto-v<version>.tar.gz` | none | the `server/proto/*.proto` definitions and `buf.yaml` |

The NPU backend in the Linux x86_64 and Windows x86_64 archives opens the
Level Zero loader at run time. On Windows the Intel NPU driver package
installs the loader. On Linux the loader is the distribution's own
package and the NPU driver is Intel's separate linux-npu-driver release,
and the user needs access to `/dev/accel/accel0` (usually the `render`
group); `docs/setup/intel-npu.md` has both. Without them the archive
still runs on CPU.

The release also carries the generated Java gRPC stubs
(`ai.pipestream:turboembed-grpc`, a jar, sources jar and pom), the
Python stub wheel (`turboembed-proto`) and the Python client library
(`turboembed`); the two wheels are on PyPI as well. The same tag
pushes two server images to GHCR,
`ghcr.io/ai-pipestream/turbo-kserve:<version>` (CPU, amd64 and arm64)
and `:<version>-cuda` (CPU and CUDA, amd64) ([release.md](docs/release.md),
Images).

What changed in each release is in [CHANGELOG.md](CHANGELOG.md), and
what a release may change is under Versions and compatibility in
release.md.

## Client libraries

| Path | What it is |
|---|---|
| `clients/rust` | `turbo-client`, unified Rust thick client combining in-process lexical/NLP analysis, local `libturbo` sessions, and pooled `turbo-kserve` gRPC offload ([README](clients/rust/README.md)) |
| `clients/python` | `turboembed`, the Python client library over the gRPC API (embeddings, reranking, document analysis), and `turboembed-proto`, generated Python gRPC stubs for every service ([README](clients/python/README.md)) |
| `clients/java` | `ai.pipestream:turboembed-grpc`, generated Java gRPC stubs |
| `clients/java-api` | `ai.pipestream:turboembed-api`, the in-process Java API (Java 21+) shared by both native bridges ([README](clients/java-api/README.md)) |
| `clients/java-panama` | `ai.pipestream:turboembed-panama`, the `libturbo` binding through the Foreign Function and Memory API (Java 25+) ([README](clients/java-panama/README.md)) |
| `clients/java-jni` | `ai.pipestream:turboembed-jni`, the `libturbo` binding through JNI (Java 21+ and Android) ([README](clients/java-jni/README.md)) |
| `clients/java-conformance` | the tests every Java binding runs, so both give the same results ([README](clients/java-conformance/README.md)) |
| `zoo-remote/` | `turbo-zoo-remote`: loading zoo models from a zoo server over gRPC or from S3 ([README](zoo-remote/README.md)) |

Clients in other languages are generated from `server/proto`
([integration.md](docs/integration.md)).

## Module layout

| Path | Contents |
|---|---|
| `core/` | `libturbo` (crate `turbo`): runtime, bundle loader, tokenizers, sessions, heads, CPU and NPU backends in `core/src`, and the CUDA, Level Zero, Metal and Hailo backends in their own directories |
| `include/turbo/` | the C header and the backend interface |
| `bundle/` | `turbo-bundle`, recipes, and the conversion containers |
| `trainer/` | `turbo-trainer`: training of bundle heads in Rust |
| `trainer/recipes` | `turbo-trainer-recipes`: pinned corpora (MASC Penn POS, MultiCoNER v2 English), the majority baseline, receipts, and the `turbo-train-head` command |
| `bench/` | `turbo-bench`, reference and peer programs, and the repository hygiene tests |
| `benchmarks/records/` | committed benchmark records |
| `server/` | `turbo-kserve` and its protos |
| `demo/` | `turbo-kserve-demo`, and the workbench page's sources |
| `turbo-web/` | `turbo-web`: the workbench page and its Connect bridge, linked by `turbo-kserve-demo` and by the server's `workbench` feature |
| `clients/` | Python and Java gRPC stubs and the Java in-process bindings (Client libraries, above) |
| `zoo-remote/` | `turbo-zoo-remote`, remote model sources for the zoo |
| `examples/` | example programs (`examples/docling`, `examples/pgvector`, `examples/qdrant`, `examples/opensearch`, `examples/manual`) |
| `scripts/` | machine setup (`scripts/setup/`), web build and end-to-end scripts, and stub packaging |
| `analysis/core`, `analysis/layers` | the document model, views, alignments and shared layer types |
| `analysis/unicode`, `analysis/encoding`, `analysis/zstd`, `analysis/normalize` | text input and normalization |
| `analysis/structure`, `analysis/sentdetect`, `analysis/sat`, `analysis/tokenize`, `analysis/langdetect`, `analysis/langspan` | structure, segmentation and language |
| `analysis/maxent`, `analysis/sequence`, `analysis/postag`, `analysis/lemmatizer`, `analysis/phrase-chunker`, `analysis/depparse`, `analysis/namefind`, `analysis/doccat`, `analysis/coref` | tagging, parsing, entity extraction, document categorization and coreference |
| `analysis/stem`, `analysis/stopword`, `analysis/hunspell`, `analysis/morfologik`, `analysis/wordnet`, `analysis/glossary`, `analysis/ngram`, `analysis/abbrev` | lexical resources |
| `analysis/numeric`, `analysis/grammar`, `analysis/geo`, `analysis/us-zip`, `analysis/pii`, `analysis/matcher` | numbers, dates, places, US ZIP Codes, PII and pattern matching |
| `analysis/embed`, `analysis/tagger`, `analysis/namefind-dl`, `analysis/gliner`, `analysis/schema-extract`, `analysis/relation`, `analysis/entity-linker`, `analysis/calibration` | neural annotators, extraction and calibration |
| `analysis/chunker`, `analysis/vector-index`, `analysis/query`, `analysis/group`, `analysis/keywords`, `analysis/eval` | chunking, retrieval and evaluation |
| `analysis/train`, `analysis/train-components`, `analysis/train-recipes`, `analysis/bpe-trainer`, `analysis/formats` | training |
| `analysis/zoo`, `analysis/pins`, `analysis/goldens`, `analysis/goldens-tool`, `analysis/fuzz`, `analysis/scratch`, `analysis/sha256`, `analysis/random` | the model zoo, the pins of tested models, golden fixtures, fuzzing, test scratch directories, the SHA-256, SHA-512 and HMAC-SHA-256 implementation every crate hashes with, and the seeded generator every crate draws from |
| `docs/` | documentation; `docs/setup/` has per-machine setup |

Crates with a `-layers` or `-gen` suffix next to these hold layer types
and data generators. [analysis.md](docs/analysis.md) has the crate by
crate table.

## Project rules

The rules every change follows are in [AGENTS.md](AGENTS.md). Among
them: no regex crate (pattern work goes through `turbo-matcher`), no
external NLP dependencies, every Rust file at most 600 lines, model
settings in the bundle rather than in code, and no result called working
until it has run on the real device. A reviewed, green pull request
merges straight into main; work that still needs testing together goes
through the `develop` branch. A pull request into `develop`, draft or ready, runs only
a compile check (`.github/workflows/compile.yml`); each push to `develop`
runs the full suite below (`.github/workflows/develop.yml`). A ready pull
request into main runs formatting, Clippy, tree checks and Windows lint,
and a draft into main runs nothing. CI tests the crates that own the changed files
and their affected consumers, including eligible doctests. It also runs
the relevant feature, client and backend tests. Shared fixtures, workspace configuration and unclassified
paths select the full set of Rust packages. The merge queue runs the
hosted checks on the combined commit. At minute 17 of each hour, CI
requests the full suite on main, including the Linux and Windows test
shards, fuzz, features, Java and Python clients, parity and backend checks.
A failed hourly run opens or updates a tracking issue. Once a night the
CUDA and Level Zero device suites run on main on real GPUs
(`.github/workflows/device-nightly.yml`, `scripts/device-suite.sh`): a
lane that fails opens or updates a bug naming the commit range since its
last passing run, a lane whose device was busy is tracked separately, and
neither ever gates a merge.

## Documentation

New to TurboEmbed? Start with the [manual](manual/SUMMARY.md): short
lessons that each make one real call and explain what comes back. The
pages below are the reference.

| Area | Pages |
|---|---|
| Library and backends | [embeddings.md](docs/embeddings.md), [cpu.md](docs/cpu.md), [cuda.md](docs/cuda.md), [levelzero.md](docs/levelzero.md), [npu.md](docs/npu.md), [metal.md](docs/metal.md), [hailo.md](docs/hailo.md), [autotune.md](docs/autotune.md), [conformance.md](docs/conformance.md) |
| Tasks and models | [reranking.md](docs/reranking.md), [extractive-qa.md](docs/extractive-qa.md), [static.md](docs/static.md), [deberta.md](docs/deberta.md), [tokenizer.md](docs/tokenizer.md) |
| Bundles, zoo and benchmarks | [bundle.md](docs/bundle.md), [zoo.md](docs/zoo.md), [zoo-container.md](docs/zoo-container.md), [licences.md](docs/licences.md), [benchmarks.md](docs/benchmarks.md), [reference-inventory.md](docs/reference-inventory.md) |
| Setup | [setup/README.md](docs/setup/README.md), [setup/cpu.md](docs/setup/cpu.md), [setup/cuda.md](docs/setup/cuda.md), [setup/intel-gpu.md](docs/setup/intel-gpu.md), [setup/intel-npu.md](docs/setup/intel-npu.md), [setup/apple-metal.md](docs/setup/apple-metal.md), [setup/hailo-8.md](docs/setup/hailo-8.md), [setup/hailo-10h.md](docs/setup/hailo-10h.md), [setup/bundles.md](docs/setup/bundles.md), [setup/release-archive.md](docs/setup/release-archive.md), [setup/verify-downloads.md](docs/setup/verify-downloads.md) |
| Analysis model and text | [analysis.md](docs/analysis.md), [normalizers.md](docs/normalizers.md), [normalization-xray.md](docs/normalization-xray.md), [text-quality.md](docs/text-quality.md), [whitespace.md](docs/whitespace.md), [codepoint-lowercase.md](docs/codepoint-lowercase.md) |
| Structure and segmentation | [tables.md](docs/tables.md), [structure-projection.md](docs/structure-projection.md), [structure-conformance.md](docs/structure-conformance.md), [segmentation.md](docs/segmentation.md), [lattice-prebuilt.md](docs/lattice-prebuilt.md), [unigram-chinese.md](docs/unigram-chinese.md), [langdetect.md](docs/langdetect.md) |
| Syntax, entities and categorization | [liblinear.md](docs/liblinear.md), [crf-namefinder.md](docs/crf-namefinder.md), [dependency-parser.md](docs/dependency-parser.md), [feedforward-dependency-parser.md](docs/feedforward-dependency-parser.md), [doccat.md](docs/doccat.md), [sentiment.md](docs/sentiment.md), [coref.md](docs/coref.md) |
| Numbers, dates and PII | [grammar.md](docs/grammar.md), [grammar-units.md](docs/grammar-units.md), [grammar-units-chinese.md](docs/grammar-units-chinese.md), [grammar-units-japanese.md](docs/grammar-units-japanese.md), [numbers.md](docs/numbers.md), [money.md](docs/money.md), [quantities.md](docs/quantities.md), [temporal.md](docs/temporal.md), [pii.md](docs/pii.md) |
| Neural extraction and graphs | [neural-annotators.md](docs/neural-annotators.md), [namefind-dl.md](docs/namefind-dl.md), [gliner.md](docs/gliner.md), [schema-extract.md](docs/schema-extract.md), [gliner2-relations.md](docs/gliner2-relations.md), [glirel-relations.md](docs/glirel-relations.md), [relation.md](docs/relation.md), [dependency-matcher.md](docs/dependency-matcher.md), [events.md](docs/events.md), [modality.md](docs/modality.md), [entity-graph.md](docs/entity-graph.md), [entity-salience.md](docs/entity-salience.md), [discourse.md](docs/discourse.md) |
| Classification and calibration | [dense-classifier.md](docs/dense-classifier.md), [model-routing.md](docs/model-routing.md), [calibration.md](docs/calibration.md) |
| Chunking and retrieval | [chunker-cut-identity.md](docs/chunker-cut-identity.md), [chunker-text-signals.md](docs/chunker-text-signals.md), [chunker-size-weight.md](docs/chunker-size-weight.md), [keywords.md](docs/keywords.md), [turboquant.md](docs/turboquant.md), [splate.md](docs/splate.md), [quality-consumers.md](docs/quality-consumers.md) |
| Training and evaluation | [cut-artifact-storage.md](docs/cut-artifact-storage.md), [encrypted-artifacts.md](docs/encrypted-artifacts.md), [eval-long-documents.md](docs/eval-long-documents.md), [bpe-trainer.md](docs/bpe-trainer.md), [namefinder-crf-evaluation.md](docs/namefinder-crf-evaluation.md), [lemma-case-evaluation.md](docs/lemma-case-evaluation.md) |
| Server and demo | [integration.md](docs/integration.md), [grpc.md](docs/grpc.md), [grpc-quickstart.md](docs/grpc-quickstart.md), [kserve.md](docs/kserve.md), [kserve-lite.md](docs/kserve-lite.md), [grpc-analysis.md](docs/grpc-analysis.md), [grpc-inspect.md](docs/grpc-inspect.md), [grpc-search.md](docs/grpc-search.md), [grpc-sink.md](docs/grpc-sink.md), [grpc-catalog.md](docs/grpc-catalog.md), [grpc-training.md](docs/grpc-training.md), [grpc-vocabulary.md](docs/grpc-vocabulary.md), [http-json.md](docs/http-json.md), [demo.md](docs/demo.md) |
| Manual | [manual/SUMMARY.md](manual/SUMMARY.md) (the lessons), [manual.md](docs/manual.md) (how lessons are written and checked) |
| Releases | [release.md](docs/release.md) |

## License

Apache-2.0; see [LICENSE](LICENSE). The CUDA backend includes a subset
of NVIDIA's CUTLASS headers under `core/cuda/cutlass/` (BSD-3-Clause;
see `core/cuda/cutlass/LICENSE.txt`). Models and datasets fetched by
the tools carry their own licences, recorded in the zoo index.
