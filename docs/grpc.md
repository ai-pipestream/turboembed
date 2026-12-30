# The gRPC server

`turbo-kserve` serves turboembed bundles over gRPC with the Open
Inference Protocol (KServe v2, `inference.GRPCInferenceService`), so a
KServe deployment, or any client of that protocol, embeds text through
the library without linking it. On the same port it serves
`turbo.result.v1.AnalysisService`: the analysis result kinds on the wire and
a capability call that lists what every loaded bundle is
(docs/grpc-analysis.md), `turbo.search.v1.TurboSearchService`, hybrid search
and index management (docs/grpc-search.md), `turbo.training.v1.TurboCatalogService`, the
model catalog: the zoo's artifacts, licence acceptances and verified
installs (docs/grpc-catalog.md), and `turbo.training.v1.TurboTrainingService`,
static models distilled from a served encoder and served as soon as they
are sealed, and classical components trained from streamed samples
(docs/grpc-training.md). It can forward what its analysis streams
complete to a downstream `turbo.sink.v1.TurboSinkService`, and serve that
service itself (docs/grpc-sink.md). This page says how to run it. What every RPC,
tensor, parameter and status of the Open Inference Protocol means, call
by call against the C interface, is in [kserve.md](kserve.md).

The server is a projection of the library: one `ModelInfer` is one write,
one run and one read on one session, the vectors go to the wire from the
library's own memory, and every error is the library's status code and
message. The backends it runs on are the ones linked into the library it
is built with, so a request answered on a CPU, an NVIDIA GPU, an Intel
GPU, an Apple GPU or a Hailo board gives the same vectors for the same
bundle at the same tier (docs/conformance.md).

## Getting it

The Linux x86_64 release archive (docs/release.md) carries
`bin/turbo-kserve`, built with the cpu, cuda and npu backends. The
Windows x86_64 archive carries `bin/turbo-kserve.exe` with the same
backends. From the tree:

```
cargo build --release -p turbo-kserve                    # cpu
cargo build --release -p turbo-kserve --features cuda    # cpu and cuda
```

`--features metal`, `levelzero`, `levelzero-onednn`, `npu` and `hailo`
link those backends; each needs what its page under `docs/` says to
build. The cpu backend is always in. The binary is
`target/release/turbo-kserve` and links the library statically: it
needs nothing beside it.

`--no-default-features --features kserve-lite` builds the light server:
KServe v2, health, the catalog, `ProjectChunks` and the admin calls
`LoadBundle`, `UnloadBundle` and `ReloadConfig`, with every other method
`UNIMPLEMENTED` ([kserve-lite.md](kserve-lite.md)).

## Starting it

```
turbo-kserve --listen 0.0.0.0:8081 \
    --model bundle=/models/bge-small-en-v1.5,device=cuda:0,sessions=4
```

The server answers gRPC as soon as it listens: `ServerLive` is true
while the bundles load, and `ServerReady` turns true once every model
and all its sessions are made. It logs `listening on ADDR:PORT`, one
`model NAME: backend=... kind=... ordinal=... precision=... dtype=... device=...`
line per loaded model (and on each `LoadBundle`), then `ready`. A model
that fails to load stops the server with a non-zero exit, naming the
model, the failing call, its status, the field it names and the
library's message.

The connection is plaintext gRPC by default: pass `--tls-cert` and
`--tls-key` for TLS, and add `--tls-client-ca` to require client
certificates (mutual TLS). Without TLS, put the listener behind whatever
your deployment uses for authentication, and listen on `0.0.0.0` only
where that is in place.

SIGTERM, what Kubernetes and `docker stop` send, and SIGINT (Ctrl-C)
stop it the same way: it logs `stopping on SIGTERM` or `stopping on
SIGINT`, closes the listener, lets every request in flight finish and
be answered, refuses new connections, logs `stopped` and exits 0. A
signal during load takes effect once the load returns; the library has
no way to stop a load part way.

The wait for requests in flight has a limit, so a stream nobody closes
cannot hold the stop. A `WatchCollection` stream, which has no end of
its own, ends at once with `UNAVAILABLE` and the message `the server is
stopping`. Any other call still open 5 s after the signal (an
`AnalyzeStream` its caller never closes, say) is cut, and the server
logs `calls still open after 5 s were cut` before `stopped`. Library
callers get the same from `Server::stop`, and choose the wait with
`Server::stop_within`, which answers whether every call ended by
itself.

### Flags

| Flag | Meaning | Absent |
|---|---|---|
| `--listen ADDR:PORT` | Where to answer gRPC (plaintext unless `--tls-cert` and `--tls-key` are set). | Required. |
| `--tls-cert FILE` | Server TLS certificate chain in PEM format; requires `--tls-key`. | Off (plaintext). |
| `--tls-key FILE` | Server TLS private key in PEM format; requires `--tls-cert`. | Off (plaintext). |
| `--tls-client-ca FILE` | Client CA bundle in PEM format for mutual TLS (mTLS); requires `--tls-cert` and `--tls-key`. Connections without a valid client certificate are refused during the TLS handshake. | Off. |
| `--bearer-token TOKEN` | Constant-time SHA-256 bearer token authorizing read/inference RPCs (`Authorization: Bearer TOKEN`); repeat for multiple tokens. `grpc.health.v1.Health/{Check,Watch}` remain unauthenticated for health probes. | Off. |
| `--bearer-token-file PATH` | File holding a bearer token authorizing read/inference RPCs (trimmed); repeat for multiple files. | Off. |
| `--admin-bearer-token TOKEN` | Constant-time SHA-256 bearer token authorizing both read/inference and state-mutating admin RPCs; repeat for multiple tokens. | Off. |
| `--admin-bearer-token-file PATH` | File holding an admin bearer token authorizing both read/inference and state-mutating admin RPCs (trimmed); repeat for multiple files. | Off. |
| `--metrics-listen ADDR:PORT` | Serve metrics on `GET /metrics` over HTTP, in the Prometheus text format (`0.0.4`) or OpenMetrics as the scraper asks ([metrics.md](metrics.md)), plus plain-text HTTP probes on `GET /livez` and `GET /readyz`. | Off. |
| `--http-listen ADDR:PORT` | Answer the HTTP/JSON routes for outside callers, `POST /v1/embeddings` and `GET /v1/models` in the OpenAI spelling, `POST /v1/rerank` in the Cohere and Jina spelling and `POST /v1/chunks`, each an adapter over a gRPC call, under this server's TLS and bearer tokens ([http-json.md](http-json.md)), plus unauthenticated `GET /livez` and `GET /readyz` probes. | Off. |
| `--learn` | Start the [local lessons](demo.md#the-learn-area) with Potion on CPU, admin writes, a private scratch folder and a workbench. All listeners must use loopback. Requires the workbench build and the HTTP catalog for the default model. | Off. |
| `--workbench-listen ADDR:PORT` | Serve the workbench page on this address, a port of its own, in plain HTTP: the page and the Connect bridge of `turbo-kserve-demo`, run in this process and calling this server's gRPC listener as any client does ([demo.md](demo.md), In the server). On a loopback address it answers only when the request's Host header is `localhost` or a loopback address ([demo.md](demo.md), The gate). Not in a build without the `workbench` feature. | Off: no second port, no page. |
| `--workbench-allow METHOD` | Also forward this method that changes the server from the workbench, `/<package>.<Service>/<Method>`; repeat for more. Needs `--workbench-listen`. | The reads only. |
| `--workbench-token-file PATH` | File holding the bearer token every call to the workbench must carry (trimmed); required when the workbench listens off loopback and forwards a write. Needs `--workbench-listen`. | `TURBO_KSERVE_WORKBENCH_TOKEN`, else no token. |
| `--workbench-user NAME` | Who the page's licence acceptances and installs are for. Needs `--workbench-listen`. | None: the page's catalog calls name no user. |
| `--workbench-server-tls-ca FILE` | CA in PEM format that the workbench verifies this server's `--tls-cert` with; required with `--workbench-listen` when the gRPC listener serves TLS. | Off. |
| `--workbench-server-tls-cert FILE` | Client certificate chain in PEM format the workbench presents to the gRPC listener; required under `--tls-client-ca`, with `--workbench-server-tls-key`. | Off. |
| `--workbench-server-tls-key FILE` | Private key in PEM format for `--workbench-server-tls-cert`. | Off. |
| `--workbench-server-tls-name NAME` | The certificate name the workbench verifies in place of the address it dials. Needs `--workbench-server-tls-ca`. | The address it dials. |
| `--workbench-manual-dir DIR` | Serve the manual's lessons under `/learn/` from this folder, read again on each request, for writing lessons ([demo.md](demo.md), The Learn area). A folder with no `SUMMARY.md` stops the server at startup. Needs `--workbench-listen`. | The lessons built into the binary. |
| `--otlp-endpoint URL` | Export OpenTelemetry traces over OTLP to `URL` (`http://`, or `https://` with `http/protobuf`), or set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_ENDPOINT`. | Off. |
| `--otlp-protocol PROTO` | OTLP wire protocol: `http/protobuf` (default) or `grpc` (`http://` only), or set `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` / `OTEL_EXPORTER_OTLP_PROTOCOL`. | `http/protobuf`. |
| `--batching SETTINGS` | Gather concurrent `ModelInfer` calls of a model into one device batch: `[model=NAME,]max_queue_delay_us=N[,preferred_batch_sizes=A:B:C][,max_queued_rows=N]`; repeat for more models (Request batching). | Off: every call takes its own session. |
| `--config FILE` | Declarative JSON file listing served models (`models` array with `bundle` or `id`, `device`, `sessions`, optional `name`, `precision`, `max_batch`, `max_seq`, `batching`), an optional default `batching`, and optional analysis `profiles` ([grpc-analysis.md](grpc-analysis.md), Configured profiles; a file of profiles alone serves the models the flags name). Read at startup, and again on SIGHUP or an admin `ReloadConfig` call (Reloading the config file, below), never for a request. Refused when missing, not a regular file, not JSON, or larger than `--max-message-bytes`. Unknown keys, and a model or batching target also given by `--model` or `--batching`, are refused. A flag that does not name that model leaves the file's values in place. Replaces `TURBO_KSERVE_CONFIG`. | Off. |
| `--model SETTINGS` | One served model; repeat for more. Its `id` setting, in place of `bundle`, names a zoo encoder bundle or a catalogue recipe the server fetches or seals before it starts (docs/kserve.md, Serving a model by id). | At least one model (from `--config`, `--model`, or `--bundle-dir`) is required unless `--admin` or `--zoo` is set. |
| `--accept-terms` | For startup models, record missing accept-first terms for the start user in the catalog's acceptance file, else the zoo home's. Terms that cannot be recorded are admitted for this start only (docs/kserve.md, Licences at load). It has no variable; `LoadBundle` and config reloads ignore it. | Off: such a model is served only once accepted. |
| `--bundle-dir DIR` | Discover immediate child directories containing `manifest.json` and serve each on `--bundle-device` with 1 session unless overridden by an explicit `--model` or `--config` model of the same name. | Off. |
| `--bundle-device DEVICE` | The device `--bundle-dir` serves on, as `device` takes it (`cpu`, `cuda:0`, ...). Needs `--bundle-dir`. | Runtime device 0, refused when its number has moved (Device names and indices). |
| `--max-message-bytes N` | The largest request message read; a larger one is refused with `RESOURCE_EXHAUSTED` before it is read. Over 2 GiB, protobuf's ceiling, the start is refused. | 64 MiB. |
| `--max-stream-bytes N` | The most bytes one call's request carries in all, every frame and its five-byte prefix counted; the frame that passes it ends the call with `RESOURCE_EXHAUSTED`. At least `--max-message-bytes`. It may pass 2 GiB: protobuf's ceiling holds one message, and each frame of a stream is a message of its own. | 2 GiB. |
| `--admin` | Answer the admin calls: the analysis service's `LoadBundle`, `UnloadBundle` and `ReloadConfig` (docs/grpc-analysis.md, both builds), the search service's `PersistIndex` and snapshot `CreateIndex` (docs/grpc-search.md), the vocabulary store's writes (docs/grpc-vocabulary.md) and the catalog's `RecordLicenceAcceptance` and `InstallModel` (docs/grpc-catalog.md), the training service's `TrainStaticModel`, `DeleteStaticModel`, `TrainComponent` and `StreamingTraining` (docs/grpc-training.md), and allow starting with zero models. Without it they refuse with `UNIMPLEMENTED`. | Off. |
| `--search-snapshot-sync true\|false` | Whether `PersistIndex` syncs a snapshot file before it replaces the destination and, on Unix, the snapshot directory after (docs/grpc-search.md). `true` costs milliseconds per call and, on Unix, keeps a reported snapshot across a crash (on Windows the renamed directory entry is not synced); `false` lets a crash lose one. | `false`. |
| `--vocabulary-dir PATH` | The vocabulary store's directory, made when it does not exist (docs/grpc-vocabulary.md). | No store: it lists nothing and refuses writes with `FAILED_PRECONDITION`. |
| `--catalog-dir PATH` | Serve the model catalog with this zoo home: the cache under `artifacts/`, the acceptance file `acceptances.json`, as the `turbo-zoo` command keeps them (docs/zoo.md). | No catalog; its calls refuse with `UNIMPLEMENTED`. |
| `--catalog-index FILE` | The zoo index the catalog serves. Needs `--catalog-dir`. | The built-in index. |
| `--catalog-store URL` | The store installs and redistributable recipe seals read first and fill: `file:///dir` or `s3://bucket/prefix` (docs/grpc-catalog.md). Needs `--catalog-dir`. | No store: each file is fetched from its address. |
| `--catalog-data DIR` | A persistent data directory several servers may share, in place of `--catalog-store`: the store, with a `public/` side clients may read directly, and the licence acceptances (docs/grpc-catalog.md, The data directory). Needs `--catalog-dir`. | No data directory. |
| `--catalog-user USER` | User checked for startup `--model`, `--config` and `--bundle-dir` loads whose licence requires acceptance, and for `--model id=...` resolution. Needs `--catalog-dir` or a zoo home (docs/kserve.md, Licences at load). Combined with `--accept-terms`, missing acceptances are recorded for `USER` instead of `$USER`. | `$USER`, else `$USERNAME`, for every startup check alike. |
| `--zoo` | Zoo mode (docs/grpc-catalog.md, Zoo mode): any caller records an acceptance and installs, a `ReadModelFile` of a permitted artifact not yet installed fetches it first, and the server may start with zero models. Needs `--catalog-dir`. | Off. |
| `--catalog-prefetch permissive` | Install every permissive artifact in the background at start (docs/grpc-catalog.md, Prefetch). Needs `--catalog-dir`. | Off. |
| `--training-dir PATH` | The directory static models are trained into, one sealed bundle per child, made when it does not exist (docs/grpc-training.md). | No training directory: every training call but `ListTeachers`, `TrainComponent` and a `StreamingTraining` component job refuses with `UNIMPLEMENTED`. |
| `--ontology-trainer-sink` | Serve `TurboSinkService.StreamDocuments` on this port and capture vocabulary evidence from the documents that arrive, for `TurboOntologyTrainerService` to train on (docs/entity-graph.md, Vocabulary capture and ontology training). | Off: the store stays empty and `StreamDocuments` answers `UNIMPLEMENTED`. |
| `--ontology-trainer-dir PATH` | The directory the vocabulary evidence, the trained revisions and the automatic training settings are kept in, made when it does not exist; a server started again on it has them back (docs/entity-graph.md, Feeding and keeping the store). | All of it is held in memory and gone when the server stops. |
| `--sink-endpoint URI` | Forward every document an `AnalyzeStream` completes to the `TurboSinkService` at this address, such as `http://sink:8081` (docs/grpc-sink.md). | No forwarding. |
| `--sink-queue-items N` | The most documents waiting for the sink; one more is dropped and counted. Needs `--sink-endpoint`. | 1024. |
| `--sink-queue-bytes N` | The most encoded bytes waiting for the sink. Needs `--sink-endpoint`. | 64 MiB. |
| `--sink-documents` | Also forward the complete graph of every `AnalyzeDocumentProgressive` call that ends with one (docs/grpc-sink.md). Needs `--sink-endpoint`. | Off. |
| `--sink-typed-offsets utf8\|utf16\|code-point` | Add the typed document projection, as `InspectDocumentGraph` answers it in these offsets, to every forwarded item carrying a graph. Needs `--sink-endpoint`. | No projection. |
| `--sink-typed-view N` | The view the typed projection is in, 0 to 65535. Needs `--sink-typed-offsets`. | 0, the source view. |
| `--sink-pii-output LIST` | What forwarded sink items about documents with PII findings carry: `none`, or a comma-separated list of `rewritten-text`, `full-text` and `detail`, within `--pii-output-allow`. Value forms are refused: values leave only through `InspectDocumentGraph` (docs/grpc-sink.md). Needs `--sink-endpoint`. | Findings only; every value withheld. |
| `--pii-output-allow LIST` | The PII output options any request may ask for: `none`, or a comma-separated list of `rewritten-text`, `full-text`, `detail`, `token`, `ciphertext` and `clear` (docs/grpc-analysis.md). | The three text options, no value form. |
| `--exchange-rates PATH` | The history of euro reference rates as the European Central Bank publishes it (`eurofxref-hist.csv`), for `turbo-numeric:converted-money` (docs/grpc-analysis.md, The country of a document and its money). Read once at start. | None: that step fails, and the others run. |
| `--pii-policy PATH` | A named redaction policy, one binary `RedactionPolicy` message; repeat for more (docs/grpc-analysis.md). | None. |
| `--pii-grant FINGERPRINT:FORMS:KINDS` | Grant the client certificate with that SHA-256 fingerprint the PII value forms in `FORMS` for the kinds in `KINDS`; repeat for more (docs/grpc-analysis.md, PII value release). | No value is released. |
| `--pii-token-key ID:VERSION:PATH` | A key PII tokens are made under; repeat for more. `--pii-token-key-active ID:VERSION` picks the one tokens are issued under. Needs `--pii-grant`. | None. |
| `--pii-encryption-key ID:VERSION:PATH` | A 32-byte key for the reversible redaction strategies and ciphertext release; repeat for more. Needs a server built with `--features pii-reversible`. Without `--pii-grant` the keys serve the named `--pii-policy` policies only. `--pii-encryption-key-active ID:VERSION` picks the one ciphertexts are made under and needs `--pii-grant`. | None. |
| `--pii-audit-endpoint URI` | The `turbo.audit.v1.TurboAuditService` that records every PII value release before it leaves. `--pii-audit-timeout-ms N` bounds the wait (5000 by default). Needs `--pii-grant`, and a grant needs it. | None. |
| `--pii-require-recorded-policy` | Apply the redaction policy a graph records to every PII values request (docs/grpc-analysis.md). Needs `--pii-grant`. | Off. |

`SETTINGS` is comma-separated `key=value` pairs:

| Setting | Meaning | Absent |
|---|---|---|
| `bundle` | The bundle directory (docs/bundle.md). | Required. |
| `device` | The device by name: `cpu`, or a backend and its ordinal there, `cuda:0`, `levelzero:0`, `metal:0`, `hailo:0` or `npu:0` (the backend alone is its device 0). Or `select` for the device `turbo_runtime_select` picks for the bundle's task, or a runtime device index (Device names and indices, below). `select` never picks a CPU; on a host with no other device, name `cpu`. | Required. |
| `sessions` | How many sessions the model has. One request holds one; a request that finds none idle is refused at once with `UNAVAILABLE`, which a client may retry. | Required, at least 1. |
| `name` | The model name requests use. | The last component of the bundle path. |
| `precision` | The tier every session of this model runs at: `PRECISION_MODEL`, `PRECISION_FASTEST` or `PRECISION_EXACT` (docs/autotune.md). | `PRECISION_MODEL`. |
| `max_batch` | The sessions' batch limit. | 0, the model's. |
| `max_seq` | The sessions' sequence limit. | 0, the model's. |

A GLiNER, GLiNER2 or GLiREL package takes the same settings
([gliner.md](gliner.md#sessions-and-limits-in-the-server)). Its
`max_batch` of 0 is one row a run, not the bundle's limit.

A bundle path may not contain a comma. Two models may not share a name.
`--listen`, `--max-message-bytes` and `--max-stream-bytes` are refused
when given twice;
`--model` repeats, once per model.
The tier and the device are the model's, not a request's: a request
that names `precision` or `device` is refused. To offer one bundle at
two tiers, serve it twice under two names:

```
turbo-kserve --listen 0.0.0.0:8081 \
    --model bundle=/models/bge-small-en-v1.5,device=cuda:0,sessions=4 \
    --model name=bge-small-en-v1.5-fastest,bundle=/models/bge-small-en-v1.5,device=cuda:0,sessions=4,precision=PRECISION_FASTEST
```

### Device names and indices

A named device loads only on the requested backend and ordinal.
`device=cuda:0` requests CUDA ordinal 0. An unlinked backend, a backend
that reports zero devices, or a known out-of-range ordinal returns
`TURBO_E_DEVICE_NOT_FOUND` (gRPC `FAILED_PRECONDITION`). If the device count
fails, or probing the requested ordinal fails, the error carries the
backend diagnostic as `TURBO_E_DEVICE_UNAVAILABLE` (gRPC `UNAVAILABLE`).
A refusal at startup stops the server from starting.
`LoadBundle` takes the same choice as `device_name`, a backend
(`DEVICE_BACKEND_*`) and an ordinal. The CPU device has ordinal 0.

Loading a sealed GLiNER, GLiNER2 or GLiREL package on a listed device
requires a matching encoder artifact. A missing artifact returns
`TURBO_E_UNSUPPORTED_OPTION`. With a matching artifact, integrity and
runtime errors can still stop the load. A package with neither
`encoder-bundle/` nor `encoder-seal.json` runs only on CPU.

For packages without `encoder-bundle/` or `encoder-seal.json`, the loader
refuses `PRECISION_FASTEST` with `TURBO_E_UNSUPPORTED_OPTION` before device
lookup; sealed packages allow `PRECISION_FASTEST` on `cuda` and `levelzero`
and refuse it on every other backend. With a valid selector
and supported precision, named lookup uses the same status rules
above.
An out-of-range or detectably shifted index returns `TURBO_E_DEVICE_NOT_FOUND`.
See [Load GLiNER packages](grpc-analysis.md#load-gliner-packages) for
automatic selection.

Device indices are the runtime's: every device of each linked backend,
in the order `turbo_version()` lists the backends, the cpu last. With
the cpu backend alone, the CPU is device 0; `turbo_runtime_device_info`
reports each index's kind and name. An index is a position, so when a
linked backend lists no device every later device moves up: on a CUDA
build started without its GPU, index 0 is the CPU. An index (`device=N`,
`LoadBundleRequest.device`, `--bundle-dir` without `--bundle-device`) is
therefore refused with `TURBO_E_DEVICE_NOT_FOUND` when a backend linked
ahead of its device lists none, or when the runtime lists no device at
that index; name the device instead. A backend that
lists fewer devices than on another host (one GPU of two) moves the
numbers too and is not seen: only a named device is held to the device
it names.

### Message and stream limits

| Limit | Default | Where |
|---|---|---|
| One request message | 64 MiB, `--max-message-bytes` | every service |
| One reply message | 256 MiB, or `--max-message-bytes` when larger | every service |
| One call's request in all | 2 GiB, `--max-stream-bytes` | every call |
| One frame of a client stream | 4 MiB recommended (`config::FRAME_BYTES`) | the client |

The [workbench in the server](demo.md#in-the-server) uses the same
`--max-message-bytes`, derived reply limit and `--max-stream-bytes`
for its Connect calls and uploads. The standalone `turbo-kserve-demo`
uses the defaults above. See [Uploads](demo.md#uploads) for the space
reserved for wrapping a frame.

Each refusal is `RESOURCE_EXHAUSTED` with no `turbo-code`; a reply over
its limit is not sent. Past one message, a request goes as a client
stream: `IndexDocuments`, `ImportDictionary`, `LearnVocabulary`,
`AnalyzeStream` and `StreamDocuments`, in frames of about 4 MiB. The
server reads a stream a frame at a time; a call that keeps what it
reads (`ImportDictionary`, `LearnVocabulary`) also stops at its own cap
(docs/grpc-vocabulary.md).

### Environment

Each variable is read when its flag is absent; a flag on the command
line replaces it. A variable holds one value, so none can be given
twice; `TURBO_KSERVE_MODELS` lists every model in one.

| Variable | Flag |
|---|---|
| `TURBO_KSERVE_LISTEN` | `--listen` |
| `TURBO_KSERVE_TLS_CERT` | `--tls-cert` |
| `TURBO_KSERVE_TLS_KEY` | `--tls-key` |
| `TURBO_KSERVE_TLS_CLIENT_CA` | `--tls-client-ca` |
| `TURBO_KSERVE_BEARER_TOKENS` | `--bearer-token` (comma-separated tokens) |
| `TURBO_KSERVE_ADMIN_BEARER_TOKENS` | `--admin-bearer-token` (comma-separated tokens) |
| `TURBO_KSERVE_METRICS_LISTEN` | `--metrics-listen` |
| `TURBO_KSERVE_HTTP_LISTEN` | `--http-listen` |
| `TURBO_KSERVE_WORKBENCH_LISTEN` | `--workbench-listen` |
| `TURBO_KSERVE_WORKBENCH_ALLOW` | `--workbench-allow` (comma-separated methods) |
| `TURBO_KSERVE_WORKBENCH_TOKEN_FILE` | `--workbench-token-file` |
| `TURBO_KSERVE_WORKBENCH_TOKEN` | The workbench's bearer token itself, read when no token file is named; it has no flag |
| `TURBO_KSERVE_WORKBENCH_USER` | `--workbench-user` |
| `TURBO_KSERVE_WORKBENCH_SERVER_TLS_CA` | `--workbench-server-tls-ca` |
| `TURBO_KSERVE_WORKBENCH_SERVER_TLS_CERT` | `--workbench-server-tls-cert` |
| `TURBO_KSERVE_WORKBENCH_SERVER_TLS_KEY` | `--workbench-server-tls-key` |
| `TURBO_KSERVE_WORKBENCH_SERVER_TLS_NAME` | `--workbench-server-tls-name` |
| `TURBO_KSERVE_WORKBENCH_MANUAL_DIR` | `--workbench-manual-dir` |
| `TURBO_KSERVE_CONFIG` | `--config` |
| `TURBO_KSERVE_MODELS` | `--model`, one or more values separated by `;` |
| `TURBO_KSERVE_BATCHING` | `--batching`, one or more values separated by `;` |
| `TURBO_KSERVE_BUNDLE_DIR` | `--bundle-dir` |
| `TURBO_KSERVE_BUNDLE_DEVICE` | `--bundle-device` |
| `TURBO_KSERVE_MAX_MESSAGE_BYTES` | `--max-message-bytes` |
| `TURBO_KSERVE_MAX_STREAM_BYTES` | `--max-stream-bytes` |
| `TURBO_KSERVE_ADMIN` | `--admin` (`1`, `true`, `yes`, `0`, `false`, `no`) |
| `TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC` | `--search-snapshot-sync` (`1`, `true`, `yes`, `0`, `false`, `no`) |
| `TURBO_KSERVE_VOCABULARY_DIR` | `--vocabulary-dir` |
| `TURBO_KSERVE_EXCHANGE_RATES` | `--exchange-rates` |
| `TURBO_KSERVE_SINK_ENDPOINT` | `--sink-endpoint` |
| `TURBO_KSERVE_SINK_QUEUE_ITEMS` | `--sink-queue-items` |
| `TURBO_KSERVE_SINK_QUEUE_BYTES` | `--sink-queue-bytes` |
| `TURBO_KSERVE_SINK_DOCUMENTS` | `--sink-documents` (`1`, `true`, `yes`, `0`, `false`, `no`) |
| `TURBO_KSERVE_SINK_TYPED_OFFSETS` | `--sink-typed-offsets` |
| `TURBO_KSERVE_SINK_TYPED_VIEW` | `--sink-typed-view` |
| `TURBO_KSERVE_SINK_SEARCH_PROJECTION` | `--sink-search-projection` (a switch, as `--sink-documents`) |
| `TURBO_KSERVE_SINK_SEARCH_QUALITY` | `--sink-search-quality` (a switch, as `--sink-documents`) |
| `TURBO_KSERVE_SINK_SEARCH_QUALITY_LANGUAGE` | `--sink-search-quality-language` |
| `TURBO_KSERVE_CATALOG_DIR` | `--catalog-dir` |
| `TURBO_KSERVE_CATALOG_INDEX` | `--catalog-index` |
| `TURBO_KSERVE_CATALOG_STORE` | `--catalog-store` |
| `TURBO_KSERVE_CATALOG_DATA` | `--catalog-data` |
| `TURBO_KSERVE_CATALOG_USER` | `--catalog-user` |
| `TURBO_KSERVE_CATALOG_PREFETCH` | `--catalog-prefetch` |
| `TURBO_KSERVE_ZOO` | `--zoo` (`1`, `true`, `yes`, `0`, `false`, `no`) |
| `TURBO_KSERVE_TRAINING_DIR` | `--training-dir` |
| `TURBO_KSERVE_ONTOLOGY_TRAINER_SINK` | `--ontology-trainer-sink` (`1`, `true`, `yes`, `0`, `false`, `no`) |
| `TURBO_KSERVE_ONTOLOGY_TRAINER_DIR` | `--ontology-trainer-dir` |
| `TURBO_KSERVE_SINK_PII_OUTPUT` | `--sink-pii-output` |
| `TURBO_KSERVE_PII_OUTPUT_ALLOW` | `--pii-output-allow` |
| `TURBO_KSERVE_PII_GRANTS` | `--pii-grant`, one or more values separated by `;` |
| `TURBO_KSERVE_PII_TOKEN_KEYS` | `--pii-token-key`, one or more values separated by `;` |
| `TURBO_KSERVE_PII_TOKEN_KEY_ACTIVE` | `--pii-token-key-active` |
| `TURBO_KSERVE_PII_ENCRYPTION_KEYS` | `--pii-encryption-key`, one or more values separated by `;` |
| `TURBO_KSERVE_PII_ENCRYPTION_KEY_ACTIVE` | `--pii-encryption-key-active` |
| `TURBO_KSERVE_PII_AUDIT_ENDPOINT` | `--pii-audit-endpoint` |
| `TURBO_KSERVE_PII_AUDIT_TIMEOUT_MS` | `--pii-audit-timeout-ms` |
| `TURBO_KSERVE_PII_REQUIRE_RECORDED_POLICY` | `--pii-require-recorded-policy` (`1`, `true`, `yes`, `0`, `false`, `no`) |

```
TURBO_KSERVE_LISTEN=0.0.0.0:8081 \
TURBO_KSERVE_MODELS='bundle=/models/a,device=cuda:0,sessions=4;bundle=/models/b,device=cuda:0,sessions=2' \
turbo-kserve
```

The library's own variables apply as well: `TURBO_AUTOTUNE_CACHE`, the
tuner's disk cache (docs/autotune.md), and each backend's (its page
under `docs/`).

### Reloading the config file

A server started with `--config` reads the file again when it gets
SIGHUP, or an admin `ReloadConfig` call (docs/grpc-analysis.md), and
serves what the file lists now, with no request refused for it:

```
kill -HUP "$(pidof turbo-kserve)"
```

- **What changes.** A model the file adds is loaded. A model whose
  settings changed (`bundle` or `id`, `device`, `sessions`, `precision`,
  `max_batch`, `max_seq`, or the batching it takes), or whose `bundle`
  path now resolves to another directory (a link pointed at a new
  bundle), is replaced. A model the file no longer lists stops serving.
  Every other model keeps its load, untouched. A bundle rewritten in
  place, in the same directory, is not a change: give the new bundle a
  directory of its own and point the file, or a link, at it.
- **Load, warm, swap.** Each new load is made beside what serves, and
  each of its sessions runs one short pass, so first-run setup happens
  before any request and a model that loads but cannot run is refused. A
  GLiNER, GLiNER2 or GLiREL package runs one short input as a call does,
  its encoder on each of its encoder sessions once and its heads over
  the last run's states; a failure names the call `gliner_warm`,
  `gliner2_warm` or `glirel_warm` and keeps the library's `turbo-code`
  for a failed encoder run (a package whose `max_seq` holds no input is
  refused with `TURBO_E_CAPACITY`, as a served call over that limit is).
  The heads get the threshold a served call gives them, so a device's
  candidate compaction is set up too.
  Then every change is swapped in at once. A request that already holds
  a replaced or dropped load, a batch it gathered included, finishes on
  it, and its sessions are released after the last of them; requests
  after the swap reach the new load. `ServerReady` and the health service
  stay `SERVING` throughout, and a replaced model keeps its metrics
  series ([metrics.md](metrics.md)), so its counters carry on. The
  warming passes are counted in no series.
- **All or nothing.** A file that does not read, a failed load or warm, a
  profile that does not pass against the models the file would serve
  (grpc-analysis.md, Configured profiles), or a served list that a
  `LoadBundle` or `UnloadBundle` call moved while the reload loaded
  (`TURBO_E_INVALID_STATE`; reload again) changes nothing: the old loads
  keep serving. A file that would leave no model on a server started
  without `--admin` or `--zoo`, or more models than `max_loaded_models`
  (`TURBO_E_CAPACITY`), is refused by its count before anything loads. SIGHUP logs `turbo-kserve: reload refused,
  nothing changed: ` and the reason; `ReloadConfig` answers with its
  `turbo-code` (docs/kserve.md, Errors), such as `TURBO_E_BUNDLE_NOT_FOUND`
  for a bundle that is not there and `TURBO_E_INVALID_ARGUMENT` for a file
  that does not read. A reload that serves logs `turbo-kserve: reloaded:
  added A; replaced B; removed C; unchanged D` (`none` for an empty list),
  and `ReloadConfig` answers the same lists and the configured profiles
  served.
- **Only the file's models.** The flags are not read again: `--batching`
  entries still join the file's, and a target both name is refused. A name
  `--model` or `--bundle-dir` serves may not appear in the file. A file
  model that `UnloadBundle` stopped is loaded again; one that a
  `LoadBundle` registered again under its name is refused until it is
  unloaded or renamed in the file. A changed default `batching` replaces
  every file model that takes it; a model from the flags or `LoadBundle`
  keeps its batcher until it is loaded again.
- **One at a time.** Reloads run one after another, and one asked for
  while the start still loads its models is refused with
  `TURBO_E_INVALID_STATE`; a SIGHUP then is taken once the start is done.
- **Device room.** Every model a reload adds or replaces is loaded and
  warmed beside what serves before the one swap, so until it lands the
  devices hold every served model and every new load of the file. Leave
  room for both. `max_loaded_models` counts the served list after the
  swap, not those loads.
- **A stop wins.** Once SIGTERM or SIGINT starts the stop, a reload loads
  nothing more and never swaps in (`TURBO_E_INVALID_STATE`, the server is
  stopping). A load already under way finishes first, since the library
  has no way to stop a load part way, and the process exits after it.

Without `--config` the server does not handle SIGHUP, which then ends the
process as it would any program. Windows has no SIGHUP: there
`ReloadConfig` reloads. The light build (docs/kserve-lite.md) reloads on
SIGHUP and on `ReloadConfig` as the full one does.

## The service

The six RPCs served, and what each answers, are in kserve.md:

| RPC | Answer |
|---|---|
| `ServerLive` | The process is up. |
| `ServerReady` | Every configured model is loaded and none is down. |
| `ModelReady` | That model is loaded and not down. |
| `ServerMetadata` | `turboembed`, and the library's version with its linked backends. |
| `ModelMetadata` | The inputs, the output, and the model's facts on its device as properties: the bundle's settings, the sessions' limits and tier, the device, and the capability cell with its conformance floor. |
| `ModelInfer` | The vectors, and the run's summary (bytes moved, allocations, where each stage ran) as response parameters. |

Every other method of the Open Inference Protocol is `UNIMPLEMENTED`.
A model is down while its device fails the short pass the server makes to
check it, after a call's pass has failed or never started
([kserve.md](kserve.md), A model that is down).
The server also serves `grpc.health.v1.Health` (`Check` and `Watch`),
reporting `SERVING` when `ServerReady` is true and `NOT_SERVING` before
load, during drain and while a model is down, and gRPC Server Reflection
(`grpc.reflection.v1.ServerReflection` and
`grpc.reflection.v1alpha.ServerReflection`) for all mounted services on
the same listener, honoring TLS/mTLS and bearer token authentication.
`turbo-kserve health [--addr ADDR:PORT] [--service NAME] [--timeout-ms N]`
makes one `Check` against a running server (the address
`TURBO_KSERVE_LISTEN`, on loopback when it is `0.0.0.0` or `::`, when
`--addr` is absent) and exits 0 on `SERVING`, 1 otherwise: the release
image's health check. Against a TLS listener, pass `--tls-ca FILE` (the
CA the server's certificate is checked against), `--tls-name NAME` when
the certificate's name is not the address, and `--tls-cert FILE` with
`--tls-key FILE` when the server requires a client certificate
(`TURBO_KSERVE_HEALTH_TLS_CA`, `TURBO_KSERVE_HEALTH_TLS_NAME`,
`TURBO_KSERVE_HEALTH_TLS_CERT`, `TURBO_KSERVE_HEALTH_TLS_KEY`). These
are the probe's client credentials, not the listener's. The release
image, its `/bundles` volume, its variables and the Kubernetes probes
for it are in docs/release.md, Images. The model zoo image's entrypoint,
health check and bucket helper are subcommands of the same binary,
`zoo-start`, `zoo-health` and `zoo-bucket` (docs/zoo-container.md).

A `ModelInfer` carries either `texts` (BYTES, `[batch]`) or token rows
`ids` and `mask` (INT32, `[batch, seq]`), with `types` optional, and
answers one `vectors` tensor (FP32, `[batch, dim]`) in
`raw_output_contents[0]`, little-endian, row-major, as the library gives
it. Its request parameters are the embedding options by their header
names: `truncate`, `max_tokens`, `prompt_role`, `normalize`, `pooling`,
`output_dim`; one left out is what the bundle says. A request that names
the outputs `vectors_int8` or `vectors_ubinary` (with or without
`vectors`) gets each of them from the same one run (kserve.md, Several
outputs from one run). A batch is one run:
to embed many texts at once, send them in one request, up to the
model's `session_info.max_batch`.

### Texts longer than the model takes

Model metadata reports the bundle's evaluation length in
`model_info.max_seq` and the session's capacity on this device in
`session_info.max_seq`. They differ
where the artifact is compiled for a fixed shape (an NPU IR or a Hailo
HEF at 128 tokens, say, for a bundle evaluated at 256 or 512), or where
`max_seq` is configured below the model's.

With no options, an embedding text is cut at `tokenizer_info.max_seq`
(`TRUNCATE_MODEL`). For static embeddings this is `static_embedding.max_length`.
A row that then does not fit the session is
refused with `OUT_OF_RANGE` (`TURBO_E_CAPACITY`, `turbo-code` 771) and a
message naming the row and the limit:

```
TURBO_E_CAPACITY: texts[0]: 203 tokens is over the session's max_seq 128
```

The server never cuts a text on its own: that is the library's rule,
and it keeps the vectors the same for the same request on every device.
A client that wants long texts cut to what the device runs asks for it
in the request:

```
"parameters": {"max_tokens": {"int64_param": 128},
               "truncate": {"string_param": "TRUNCATE_RIGHT"}}
```

`max_tokens` is the budget per row, specials included, at most
`session_info.max_seq`; `truncate` says which end to cut (`TRUNCATE_LEFT`
keeps the end), and `TRUNCATE_NONE` refuses instead. Rows sent as
tokens are never cut: a row longer than `session_info.max_seq` is the
same `OUT_OF_RANGE`.

Errors are gRPC statuses with the library's status name and message,
and trailing metadata `turbo-code` and `turbo-field` (kserve.md,
Errors).

### TLS, Prometheus metrics, and gRPC deadlines

Pass `--tls-cert FILE` and `--tls-key FILE` (`TURBO_KSERVE_TLS_CERT` and
`TURBO_KSERVE_TLS_KEY`) to serve TLS over the gRPC listener. Adding
`--tls-client-ca FILE` (`TURBO_KSERVE_TLS_CLIENT_CA`) enables mutual TLS
(mTLS) and refuses any connection that does not present a client
certificate signed by a CA in `FILE`.

Pass `--metrics-listen ADDR:PORT` (`TURBO_KSERVE_METRICS_LISTEN`) to
serve metrics on `GET /metrics`, in the Prometheus text format or, to a
scraper that asks for it, OpenMetrics. This separate listener is
plaintext and unauthenticated, even when the gRPC listener uses TLS.
Bind it to loopback or a trusted internal interface. Every family, its
labels, and the convention they follow are in [metrics.md](metrics.md):
gRPC calls by method and status, and per served model the wait for a
session apart from the device time of each forward pass.

Both `--metrics-listen` and `--http-listen` also serve unauthenticated,
plain-text HTTP health probes with no model data in the response:
`GET /livez` returns `200 OK` (`ok`) while the process is up;
`GET /readyz` returns `200 OK` (`ready`) under the same truth as
`ServerReady` (not draining, every configured model loaded and none
down) and `503 Service Unavailable` (`not ready`) otherwise;
`GET /readyz?model=NAME` answers the same truth as `ModelReady` for one
served model.

Optional OpenTelemetry trace export over OTLP is off by default and
enabled with `--otlp-endpoint URL` (or
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_ENDPOINT`)
and `--otlp-protocol http/protobuf|grpc` (or
`OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` / `OTEL_EXPORTER_OTLP_PROTOCOL`;
service name from `OTEL_SERVICE_NAME`, default `turbo-kserve`). The
endpoint must include a host. A protocol with no endpoint leaves export
off, and an unknown protocol is refused. gRPC export takes `http://`
endpoints only; startup refuses `https://` with `grpc`. HTTP export to
an `https://` endpoint needs the `catalog-http` feature; without it
startup refuses the configuration. Incoming W3C `traceparent` metadata
(gRPC) and
headers (HTTP) are honored so a caller's trace continues through the
server. A `traceparent` whose sampled flag is unset is not recorded.
Each `ModelInfer` call
emits a server span (`inference.GRPCInferenceService/ModelInfer`) with
child spans for `priority_queue_wait`, `session_acquire`,
`tokenization`, `device_execution` (carrying `device.backend`,
`device.name`, and `batch.size`), and `result_encoding`. Span attributes
carry `model.name`, `model.revision`, `device.backend`, `device.name`,
`device.precision`, and `turbo.code` on failure; they never carry
request text or vectors. Spans are encoded directly with `prost` and
exported asynchronously over `tonic` (gRPC) or HTTP/protobuf with no
additional external crates.

Pass `--http-listen ADDR:PORT` (`TURBO_KSERVE_HTTP_LISTEN`) to answer
the HTTP/JSON routes of [http-json.md](http-json.md) on another
listener, for outside callers that speak the OpenAI embeddings API or
the Cohere and Jina rerank API, or want chunks over HTTP.
Each route is an adapter over a gRPC call and is held to that call's
bearer tokens, limits, lanes and deadlines; the listener serves TLS, and
asks for client certificates, when the gRPC listener does. Services
inside the system call gRPC. Off unless set.

Bearer token authentication (`--bearer-token` / `--bearer-token-file` /
`--admin-bearer-token` / `--admin-bearer-token-file` or
`TURBO_KSERVE_BEARER_TOKENS` / `TURBO_KSERVE_ADMIN_BEARER_TOKENS`) checks
`authorization: Bearer <token>` in constant time against SHA-256 digests:
infer tokens authorize read/inference RPCs and return `PERMISSION_DENIED` on
state-mutating admin RPCs, while admin tokens authorize both.
`grpc.health.v1.Health/{Check,Watch}` are exempt so `turbo-kserve health`
succeeds without embedding credentials.

Per-call `x-turbo-priority` metadata (`interactive` or `bulk`) routes
`ModelInfer`, `AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`,
`AnalyzeDocumentProgressive`, `Search`, `IndexDocuments`, and `Reindex`
through a bounded two-lane session queue
(`MAX_QUEUE_DEPTH`) in front of each model's session pool, whenever the
call needs a model session (`ProjectChunks` without a query, for example,
takes none). `interactive`
preempts queued `bulk` work while yielding one slot every
`MAX_INTERACTIVE_BURST` grants so bulk ingest never starves; excess queued
callers are refused immediately with `UNAVAILABLE` (`TURBO_E_BUSY`).
The encoder sessions of a GLiNER, GLiNER2 or GLiREL package stand behind
the same queue: a `turbo:gliner` or `turbo:zero-shot-relations` step of
`AnalyzeDocumentProgressive` asks for a session in its call's lane
([gliner.md](gliner.md), Sessions and limits in the server).
A step of `AnalyzeDocumentProgressive` that is refused this way, an
embedding step, a tagging head step, a query step or one on a package,
does not end the call: the step's `AnalysisStepFailure` carries
`TURBO_E_BUSY`, and so does each layer it could not write, with the
error kind `LAYER_ERROR_KIND_BUSY` ([grpc-analysis.md](grpc-analysis.md)).
The value may also be spelled `PRIORITY_INTERACTIVE` or `PRIORITY_BULK`,
and surrounding whitespace is ignored; any other value, or one that is not
ASCII, is refused with `INVALID_ARGUMENT` by every call that reads the
header.

When the header is absent, `AnalyzeQuery`, `RerankAndHighlight`,
`ProjectChunks`, `AnalyzeDocumentProgressive`, and `Search` queue as
`interactive`, and `IndexDocuments` and `Reindex` queue as `bulk`.
`ModelInfer` without the header does not queue: it takes an idle session
at once, and is refused immediately with `UNAVAILABLE` (`TURBO_E_BUSY`)
when every session is held or when either priority lane has waiters
(on a model with request batching, below, it waits with the `bulk` calls
instead).
`AnalyzeStream` ignores the header. Its document-graph batches take no
session. Its model-backed batches never join either lane: a batch takes an
idle session as `bulk` work without waiting behind queued `bulk` calls,
except that while `interactive` calls are queued it yields until they have
had `MAX_INTERACTIVE_BURST` (8) grants in a row and then takes the idle
session anyway; a batch that gets no session waits in the stream's own
backlog.

### Request batching

Many clients send one text or one small list per call, from many
connections at once. Unbatched, ten such calls are ten forward passes
of one row, or nine refusals when the model has one session. With
`--batching` (`TURBO_KSERVE_BATCHING`) a model gathers the `ModelInfer`
calls that arrive together into one device batch:

```
turbo-kserve --listen 0.0.0.0:8001 --model bundle=/models/e5,device=cuda:0,sessions=2 \
  --batching max_queue_delay_us=2000
```

| Setting | Meaning | Absent |
|---|---|---|
| `model=NAME` | The served model the settings are for. | Every model with no entry of its own, a model `LoadBundle` adds later included. |
| `max_queue_delay_us=N` | How long the oldest queued call waits for others to join its batch, in microseconds. `0` is no batching for that model. | Required. |
| `preferred_batch_sizes=A:B:C` | Row counts a batch of several calls is cut to: the batch runs as soon as it reaches the largest, and is cut to the largest size its whole calls come to. Rows left under the smallest size when the delay ends still run. A size over the session's `max_batch` is never formed. | Any size up to the session's `max_batch`. |
| `max_queued_rows=N` | The most rows that wait at once, across the model's lanes. A call past it is refused at once with `UNAVAILABLE` (`TURBO_E_BUSY`), like a full session queue. Rows of a call nobody waits for any more (its deadline passed, or its caller went away) are given up before a call is refused for them. Never under one session's `max_batch`. | 1024. |

What joins a batch: embedding calls that give `texts` (including calls
that name `vectors_int8` or `vectors_ubinary`, which join the F32 batch
of their options and code their own rows from the shared result), and
rerank calls, on the same model, in the same priority lane, with the
same parameters. Calls with token rows (`ids` and `mask`), single-output
calls carrying `int8_ranges` (`QUANTIZE_INT8`), extractive QA and every
other RPC run as they do without batching. A model whose sessions take one row is never batched,
and no batch holds more rows than the session's `max_batch`. That is the
bound on a fixed-shape device (the NPU, Hailo) too: its session takes
the rows it was made for and no more, and `preferred_batch_sizes` names
the sizes to form under that.

The rules a batch keeps:

- **The answer is the call's own.** Each call gets its rows of the
  shared result, with its own `batch`, `bytes`, `input_tokens`,
  `truncated_rows`, `empty_rows`, `zero_rows` and query token counts,
  and its vectors or scores are bit for bit what the call gets alone on
  the same session. Only `h2d_bytes`, `d2h_bytes`, `host_allocs` and
  `device_allocs` describe the shared forward pass instead of the call.
  A batched answer owns a copy of its bytes, so the session goes back to
  its pool as soon as the pass is read.
- **A deadline wins over the delay.** A queued call whose `grpc-timeout`
  falls inside the delay ends the wait: its batch asks for a session at
  once. A call that runs out of time while queued is refused on time and
  never reaches the device.
  The global and per-lane counters include each cancelled call once,
  before a reader can see the space it freed in the queue.
- **A lane is never held for another.** `interactive` calls batch only
  with `interactive` calls, and their batch asks for its session in the
  `interactive` lane, ahead of queued `bulk` batches under the same
  `MAX_INTERACTIVE_BURST` rule as unbatched calls. A call with no
  `x-turbo-priority` waits with the `bulk` ones instead of being refused
  when every session is held.
- **One call's failure is its own.** When the shared write or run is
  refused (one call's text is over the limit under `TRUNCATE_NONE`, for
  example), each call of the batch runs alone on the same session and
  gets its own answer or its own error.

Calls that arrive while a batch waits for a busy session join it, so a
loaded model forms full batches with no added delay. On an idle model a
call that arrives alone waits out `max_queue_delay_us` for company that
does not come, and the server's timers tick in whole milliseconds, so
the wait can run up to about a millisecond past the delay. A lone caller
so pays for batching it does not get. In the serving record on an RTX
4080 SUPER under `benchmarks/records/serving/` (bge-small-en-v1.5, one
session of 64 rows, a 2000 microsecond delay), one closed-loop client
went from 1.0 ms a call to 4.2 ms, eight clients from 8.0 ms to 4.7 ms,
and 64 clients from 65 ms to 7.0 ms at 9.4 times the calls per second
([benchmarks.md](benchmarks.md), Serving records). Set the delay to what
a lone call may lose. Each call's wait, the delay
included, is in `turbo_kserve_model_queue_wait_seconds`; the calls joined
per batch are in `turbo_kserve_model_batch_requests` and the rows per
forward pass in `turbo_kserve_batch_size` ([metrics.md](metrics.md)).

### Deadlines

Per-call `grpc-timeout` metadata is propagated into unary (`ModelInfer`,
`AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`, `Search`, `CreateIndex`, `Reindex`)
and streaming (`AnalyzeStream`, `AnalyzeDocumentProgressive`, `IndexDocuments`)
workers.
When a deadline expires, in-flight batches and pipeline steps stop
cooperatively, return held model sessions to their pool, release stream
queue room, and answer `DEADLINE_EXCEEDED`. Positive timeout budgets are
not shortened, including budgets of 15 ms or less. Deadline timers are
released when the final active call or worker drops its deadline handle.

## The proto

Browsers reach these services only through generated Connect-ES clients
with the binary codec, by way of the demo's allowlisted Connect proxy;
there is no JSON front end (docs/demo.md, AGENTS.md).

`server/proto/open_inference_grpc.proto` is the Open Inference
Protocol's own file (`inference`), vendored (Apache-2.0); its first lines
say where from, and `server/proto/health.proto` is the standard gRPC health
protocol (`grpc.health.v1`). First-party TurboEmbed definitions live under
versioned `turbo.<name>.v1` packages:

- `turbo.result.v1` (`server/proto/turbo_analysis.proto`, `server/proto/turbo_typed_annotations.proto`, `server/proto/turbo_pii_policy.proto`): the analysis result layer's messages, typed document annotations, the typed PII redaction policy, and `AnalysisService` (docs/grpc-analysis.md, docs/grpc-inspect.md).
- `turbo.search.v1` (`server/proto/turbo_search.proto`): hybrid search, index lifecycle, aliases, collections, and `TurboSearchService` (docs/grpc-search.md).
- `turbo.vocabulary.v1` (`server/proto/turbo_vocabulary.proto`): the vocabulary store and `TurboVocabularyService` (docs/grpc-vocabulary.md).
- `turbo.training.v1` (`server/proto/turbo_training.proto`): the model catalog (`TurboCatalogService`, docs/grpc-catalog.md) and static model and component training (`TurboTrainingService`, docs/grpc-training.md).
- `turbo.sink.v1` (`server/proto/turbo_sink.proto`): the document sink and `TurboSinkService` (docs/grpc-sink.md).
- `turbo.audit.v1` (`server/proto/turbo_audit.proto`): the acknowledged PII access audit, `TurboAuditService` (docs/grpc-analysis.md, PII value release).

Generate a client from any of them in any language with gRPC, or use the
published release artifacts (`scripts/package-proto-stubs.sh`,
docs/release.md):

- **Proto archive**: `turboembed-proto-v<version>.tar.gz` (plus `.sha256`),
  containing `proto/*.proto`, `proto/buf.yaml`, `licenses/LICENSE`, and
  `licenses/NOTICE`.
- **Java Maven stub artifact**: `ai.pipestream:turboembed-grpc:<version>`
  (`turboembed-grpc-<version>.jar`, `turboembed-grpc-<version>-sources.jar`,
  `turboembed-grpc-<version>.pom`, and `.sha256`), built by the clients'
  Gradle build (`clients/java/build.gradle`) with pinned
  `com.google.protobuf:protoc:4.36.2` and
  `io.grpc:protoc-gen-grpc-java:1.85.1` from
  `clients/gradle/libs.versions.toml` (`clients/java/src/test/java/ai/pipestream/turboembed/ClientSmoke.java`).
- **Python wheel stub package**: `turboembed_proto-<version>-py3-none-any.whl`
  (plus `.sha256`), generated by `clients/python/build_wheel.py` with pinned
  `grpcio-tools==1.85.0` and `protobuf==7.36.2`; it requires
  `grpcio>=1.85.0` and `protobuf>=7.35.1,<8` on Python 3.10 or newer
  (`clients/python/smoke_test.py`). The same wheel is on PyPI as
  `turboembed-proto` (docs/release.md, PyPI).
- **Python client library**: `turboembed-<version>-py3-none-any.whl`
  (plus `.sha256`), the typed client over these stubs
  (`clients/python/turboembed`, [README](../clients/python/README.md)),
  requiring `turboembed-proto==<version>`
  (`clients/python/client_test.py`). It is on PyPI as `turboembed`.

The server build compiles `server/proto/*.proto` with a Rust protobuf
compiler, so building the server needs no external `protoc`.

### Proto compatibility policy

Every pull request that touches `server/proto/` runs `buf lint` and
`buf breaking` (`server/proto/buf.yaml`) in CI against `main`.

- **What counts as breaking**: removing or renaming a package, service, RPC,
  message, field, oneof, or enum value; changing a field's tag number, wire
  type, label (`repeated` vs scalar), or oneof membership; or changing an
  RPC's request/response message type or streaming mode (`FILE` and
  `WIRE_JSON` breaking rules). When a field or enum value is retired within a
  major package version, both its numeric tag (`reserved 6;`) and its name
  (`reserved "old_field";`) must be reserved. Adding new optional/repeated
  fields with unused tag numbers, new enum values, new messages, or new RPCs
  is non-breaking within `v1`.
- **How `v2` is introduced**: a change that cannot be expressed additively in
  `turbo.<name>.v1` is introduced as a new sibling package `turbo.<name>.v2`
  in its own `.proto` file, registered on the same `tonic` server beside the
  `v1` service rather than modifying `turbo.<name>.v1` in place.
- **How long `v1` stays served**: once `turbo.<name>.v2` is introduced,
  `turbo-kserve` continues serving `turbo.<name>.v1` on the same listener for
  at least one full minor release cycle (and at least 6 months after the first
  release containing `v2`) before `v1` may be removed in a subsequent major
  release.

#### PII and result envelope freeze

`turbo.result.v1` and `turbo.audit.v1` follow the policy above with
no exceptions. `turbo.result.v1` covers the typed annotations, the analysis
service and the redaction policy messages (`turbo_typed_annotations.proto`,
`turbo_analysis.proto`, `turbo_pii_policy.proto`). A field is only ever
added, a retired field is deprecated or reserved and never reused, and
`server/proto/buf.yaml` ignores only the two third-party files
(`open_inference_grpc.proto`, `health.proto`).

Deprecated fields that are never populated. The validators refuse any of
them when it is set:

| Message | Field | Replaced by |
| --- | --- | --- |
| `PiiMention` | `string kind = 1` | `PiiKindRef kind_ref = 10` |
| `PiiMention` | `string confidence_tier = 2` | `PiiConfidenceTier confidence = 11` |
| `PiiMention` | `string normalized = 3` | `PiiValue value = 4` |

Reserved numbers and names:

| Message | Reserved | Why |
| --- | --- | --- |
| `TypedLayer` | 4, `status_detail` | the typed `LayerError error = 11` |
| `ViewInfo` | 3, `status_detail` | the typed `LayerError` |
| `LayerInfo` | 4, `status_detail` | the typed `LayerError` |
| `MappingPayload` | 2, `artifact` | an immutable artifact reference, not implemented |
| `SchemaLimits` | 2 to 4, `max_label_sets`, `max_fields`, `max_depth` | the crate's own limits |

`PiiMention` 8 and 9 were never used and are not reserved; a later field
may take them.

Every enum the PII work added has `UNSPECIFIED = 0`, and the validators
refuse it wherever the server reads one: in a typed result, a redaction
policy, a request option, or an audit event before it is sent. Every field
the PII work added has a comment that says what it holds and its unit or
encoding.

`PII_WITHHELD_REASON_NOT_ALLOWED_BY_POLICY` is produced by the per-kind
release ceiling in the redaction policy, added as new fields
only: `PiiKindRule.release_ceiling` (7, `PiiReleaseCeiling`)
and `InspectDocumentGraphRequest.pii_policy` (8, `PiiReleasePolicy`).
Ciphertext release (`PiiValueCiphertext`) was added the same way,
as new fields only.

The audit event id keeps its `turbo-pii-access-v1` domain while its
inputs grew with the per-mention redaction policy fields. A release
retried across the upgrade to this version therefore records a second
event instead of folding into the first; audit consumers should expect
those duplicates around the deploy.

## A client call

With [grpcurl](https://github.com/fullstorydev/grpcurl), against a
server started as above with `testdata/tiny-bert-bundle` (server
reflection is on by default, so `-import-path` and `-proto` are
optional):

```
grpcurl -plaintext localhost:8081 list
grpcurl -plaintext localhost:8081 describe turbo.result.v1.AnalysisService

grpcurl -plaintext localhost:8081 inference.GRPCInferenceService/ServerReady

grpcurl -plaintext -d '{"name": "tiny-bert-bundle"}' \
    localhost:8081 inference.GRPCInferenceService/ModelMetadata

grpcurl -plaintext -d '{"model_name": "tiny-bert-bundle",
         "parameters": {"prompt_role": {"string_param": "PROMPT_QUERY"}},
         "inputs": [{"name": "texts", "datatype": "BYTES", "shape": [2],
                     "contents": {"bytes_contents": ["aGVsbG8=", "d29ybGQ="]}}]}' \
    localhost:8081 inference.GRPCInferenceService/ModelInfer
```

`bytes_contents` are the texts, base64 in JSON as grpcurl wants them.
The reply's `raw_output_contents[0]` is `batch × dim` little-endian
floats, base64 in grpcurl's JSON; its `outputs[0].shape` gives the two
extents, and its `parameters` the run's summary.

From Rust, the crate's generated client does the same:

```rust
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::{InferTensorContents, ModelInferRequest};

let mut c = GrpcInferenceServiceClient::connect("http://localhost:8081").await?;
let r = ModelInferRequest {
    model_name: "tiny-bert-bundle".into(),
    inputs: vec![InferInputTensor {
        name: "texts".into(),
        datatype: "BYTES".into(),
        shape: vec![2],
        contents: Some(InferTensorContents {
            bytes_contents: vec![b"hello".to_vec(), b"world".to_vec()],
            ..Default::default()
        }),
        ..Default::default()
    }],
    ..Default::default()
};
let resp = c.model_infer(r).await?.into_inner();
let dim = resp.outputs[0].shape[1] as usize;
let floats: Vec<f32> =
    resp.raw_output_contents[0].chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
let rows: Vec<&[f32]> = floats.chunks(dim).collect();
```

## Tests

`cargo test -p turbo-kserve` starts the server in-process on the CPU
with `testdata/tiny-bert-bundle` and calls every RPC over gRPC with a
real client: readiness before and after load, the metadata, texts and
token rows in both encodings against the bundle's reference vectors,
every parameter and its refusals, the batch and sequence limits, a tier
per model, every session held, a message over the limit, the analysis
result round trips, the capability listing across load and unload, and
the named-limit refusals, plus the binary itself. Nothing is mocked. On
a machine with another backend, serve a bundle on that device and run
the same calls; the vectors are checked against the reference the same
way (docs/conformance.md).
