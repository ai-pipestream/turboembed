# The light server build

`turbo-kserve` builds two ways from one source tree. The default build is
the full server. The light build is an embedding server that keeps chunk
projection: it links less, starts the same way, and answers
`UNIMPLEMENTED` for everything it does not serve.

```
cargo build --release -p turbo-kserve                                            # full
cargo build --release -p turbo-kserve --no-default-features --features kserve-lite   # light
```

The switch is the cargo feature `full`, which is in the default set.
`kserve-lite` is the light build's own default set (`catalog-http` and
`tls`, as the full build has them); with `full` beside it the result is
the full build. A backend feature (`cuda`, `metal`, `levelzero`, `npu`,
`hailo`) goes with either.

## What each build serves

| Service | Full | Light |
|---|---|---|
| `inference.GRPCInferenceService` (KServe v2, [kserve.md](kserve.md)) | all | all |
| `grpc.health.v1.Health` | all | all |
| `turbo.training.v1.TurboCatalogService` ([grpc-catalog.md](grpc-catalog.md)) | all | all |
| `grpc.reflection.v1` and `v1alpha` | all | all, listing only the services in this column |
| The HTTP/JSON edge (`--http-listen`, [http-json.md](http-json.md)) | all | `POST /v1/embeddings`, `POST /v2/embed` and `GET /v1/models` (`ModelInfer` and `Capabilities`). `POST /v1/rerank` and `POST /v1/chunks` answer 501, the `UNIMPLEMENTED` of the full-only calls they make |
| `turbo.result.v1.AnalysisService` ([grpc-analysis.md](grpc-analysis.md)) | all | `Capabilities`, `ProjectChunks`, and the admin calls `LoadBundle`, `UnloadBundle` and `ReloadConfig` |
| `turbo.search.v1.TurboSearchService` | all | none |
| `turbo.vocabulary.v1.TurboVocabularyService` | all | none |
| `turbo.training.v1.TurboTrainingService` | all | none |
| `turbo.sink.v1.TurboSinkService` (with a receiver) | all | none |

`ModelInfer` is the same call in both: embeddings, sparse terms, token
vectors, rerank and extractive QA from the bundles the server loaded.
`ProjectChunks` ([grpc-inspect.md](grpc-inspect.md)) reads a document
graph the caller built, so a pipeline that chunks in process, embeds
through `ModelInfer` and writes its `Chunks` and `Vectors` layers into a
graph can project them and score a query against them on a light server.
A graph carrying a layer whose crate the light build does not link (an
entity link, a relation, a schema extraction, a keyword, group or
abbreviation layer, a GLiNER span) is refused by that layer's name, as an
unknown layer is.

A light server does not load GLiNER or relation packages, bind
vocabularies to a bundle, or serve analysis profiles. A GLiNER, GLiNER2
or GLiREL package given as a model is refused at start naming the build, as a
full-only flag is, where any other directory without a `manifest.json`
is `TURBO_E_BUNDLE_NOT_FOUND`.

The admin calls `LoadBundle`, `UnloadBundle` and `ReloadConfig` are the
full build's own handlers, under the same `--admin` flag and admin
bearer tokens: without `--admin` each answers `UNIMPLEMENTED` naming the
flag, as on a full server. So a light fleet adds and drops models while
serving, by call or by reloading its `--config` file (on SIGHUP or by
`ReloadConfig`, docs/grpc.md, Reloading the config file). `LoadBundle`
refuses a GLiNER or GLiNER2 package as the start does
(`TURBO_E_UNSUPPORTED_TASK`), and a request that sets `vocabulary`
(field 13) with `TURBO_E_UNSUPPORTED`, each naming the build; neither
registers anything.

## Telling the builds apart

`Capabilities` lists the full gRPC path of every method the server
answers in `CapabilitiesResponse.methods` (field 7), sorted. A method
that is not listed answers `UNIMPLEMENTED` whatever the request; a client
reads the list once and does not probe. A listed method can still refuse
a call by how the server was started, as a catalog call does without
`--catalog-dir`. On a light server the list holds the KServe v2,
health, catalog and reflection methods and, of the analysis service,
`Capabilities`, `LoadBundle`, `ProjectChunks`, `ReloadConfig` and
`UnloadBundle` (each as `/turbo.result.v1.AnalysisService/<method>`).
The admin calls are listed whether or not the server was started with
`--admin`, as the catalog's are without `--catalog-dir`. The sink
receiver's method is listed only by a full server started with a
receiver.

The rest of the listing follows what the build can do: a light server
reports no `profiles`, no `server.stream` limits, and `head_steps` and
`vocabulary` empty on every bundle.

A full-only method of the analysis service answers `UNIMPLEMENTED` with a
message naming the build:

```
AnalyzeDocumentProgressive is not served by the kserve-lite build; it needs the full turbo-kserve
```

A method of a service the light build does not mount answers the plain
`UNIMPLEMENTED` gRPC gives any unknown path.

## Flags and variables

The light binary reads the same command line and environment as the full
one. A flag or variable of a service it does not serve is refused at
start by name, before its value is read, so a deployment that moves to
the light build cannot keep a setting that would silently do nothing:

- every `--sink-*` flag and `TURBO_KSERVE_SINK_*` variable;
- every `--pii-*` flag and `TURBO_KSERVE_PII_*` variable except
  `--pii-output-allow`, which governs what `ProjectChunks` may answer;
- `--exchange-rates`, `--ontology-trainer-dir`, `--ontology-trainer-sink`,
  `--search-snapshot-sync`, `--training-dir`, `--vocabulary-dir` and
  their variables;
- every `--workbench-*` flag and `TURBO_KSERVE_WORKBENCH_*` variable:
  the light build links neither the workbench page nor its bridge
  ([demo.md](demo.md), In the server).

```
--vocabulary-dir: the kserve-lite build does not serve this; it needs the full turbo-kserve (docs/kserve-lite.md)
```

The usage text a light server prints after an argument error names the
build on its first line and lists only the flags and variables it
accepts. Every known flag is on one of two lists in
`server/src/config/lite.rs`, refused or kept, and a test fails while a
flag is on neither.

Operational settings stay: `--otlp-endpoint`, `--otlp-protocol` and the
`OTEL_EXPORTER_OTLP_*` and `OTEL_SERVICE_NAME` variables export traces as
in the full build, and `--metrics-listen` and `--http-listen` answer the
`GET /livez` and `GET /readyz` probes ([grpc.md](grpc.md)).

A model named by id (`--model id=ID`, docs/kserve.md, Serving a model by
id) is served when the zoo index has an encoder bundle of it; the light
build seals no catalogue recipe, and an id naming only a recipe is
refused saying so.

A `--config` file's `models` and `batching` are read as in the full
build, and its messages name only those two keys. Its `profiles` key defines analysis profiles for
`AnalyzeDocumentProgressive`, which the light build does not serve, so a
file that has the key is refused at start the same way, naming
`profiles`.

## What the light build links

The light build leaves out the crates only the full services use: the
tagger and its head steps, GLiNER, relations, schema extraction, entity
linking, keywords, groups, abbreviations, name finding, the query
analyzer, suggestions, WordNet, the SaT segmenter, document structure,
the bundle converter, the training components and TurboQuant index
storage. `bench/tests/tree/kserve_lite.rs` holds the list of workspace
crates the light build links and compares it with Cargo's resolved graph,
so a crate that joins the light binary does so by an edit to that list.

Tests: `cargo test -p turbo-kserve --no-default-features --features
kserve-lite` builds every server test target; a test of a full-only
service carries `#![cfg(feature = "full")]` and is empty in the light
build, and `server/tests/kserve_lite.rs` covers the light server over
gRPC.
