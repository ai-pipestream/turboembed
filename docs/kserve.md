# The Open Inference Protocol over gRPC

This is the mapping of the Open Inference Protocol's gRPC service
(KServe v2, `inference.GRPCInferenceService`) onto the C interface,
`include/turbo/turbo.h`. A server that follows it is a projection of the
library: every answer it gives comes from a `turbo_*` call named here,
and it adds nothing the header does not have. No option has a second
name, no value is filled in that the header does not fill in, and no
vector is changed after `turbo_result` gives it.

The messages are those of `open_inference_grpc.proto` in the Open
Inference Protocol specification. KServe's `grpc_predict_v2.proto` has
the same messages and field numbers, less
`ModelMetadataResponse.properties` and the `double_param` and
`uint64_param` choices of `InferParameter`; a client built from it reads
every response here except the properties. This document covers the
gRPC binding only.

Status names below are the header's without the `TURBO_E_` prefix
where a table has no room for it; enum values written as text are the
header constant without the `TURBO_` prefix, as in the bundle manifest
(docs/bundle.md): `TRUNCATE_RIGHT`, `DTYPE_F32`, `CAP_SUPPORTED`.

## Serving a bundle

One served model is one bundle loaded on one device. The server makes
one `turbo_runtime` (`turbo_runtime_create`), one `turbo_context` per
device it uses (`turbo_context_create`), and for each model one
`turbo_model` (`turbo_model_load`) and a fixed number of sessions
(`turbo_session_create`), all made with the same `turbo_session_desc`.

The model name is the bundle: the name of the bundle directory, the
last component of the path handed to `turbo_model_load`, exactly as it
is spelled, unless the configuration gives the model a `name`. A path
whose last component is empty (a trailing `/`), `.` or `..` names no
bundle, and the server refuses to start. Two models with the same name
cannot be served together; the server refuses to start. One bundle may
be served under two names, each with its own device and precision. The
model has one version, its `turbo_model_info.revision`.

These are set in the server's configuration, per model, and never by a
request:

| Setting | Header | Absent |
|---|---|---|
| `bundle` | `bundle_path` of `turbo_model_load` | Required, unless `id` is given. |
| `id` | A model the server fetches or seals itself, in place of `bundle` (Serving a model by id) | `bundle` is given instead. |
| `name` | The model name requests use; no header call. | The last component of `bundle`, or of `id`. |
| `device` | the runtime device index for `turbo_context_create`, or `select` for the index `turbo_runtime_select` gives for the bundle's `TURBO_TASK_*` | Required. The header has no default device. For every task, `turbo_runtime_select` never picks a CPU, so on a host with no other device that runs the bundle's task `select` fails with `TURBO_E_DEVICE_NOT_FOUND` and the server exits; name the CPU's index explicitly to run on it. |
| `precision` | `turbo_session_desc.precision`: `PRECISION_MODEL`, `PRECISION_FASTEST` or `PRECISION_EXACT` | 0, `TURBO_PRECISION_MODEL`. |
| `max_batch` | `turbo_session_desc.max_batch` | 0, the model's. |
| `max_seq` | `turbo_session_desc.max_seq` | 0, the model's. |
| `sessions` | how many sessions `turbo_session_create` makes | Required, at least 1. |

The device and precision are therefore per model, not per request. The
header fixes a session's compute dtype at `turbo_session_create` and has
no per-run choice, so a request cannot name either; a request parameter
`precision` or `device` is an unknown parameter (Errors).

The command line gives each model as one `--model` of comma-separated
settings, so a bundle path may not contain a comma, reads a declarative
JSON model list from `--config FILE`, or discovers immediate child bundle
directories from `--bundle-dir`. `TURBO_KSERVE_CONFIG` names that file
when `--config` is absent; when both are set, the flag's path is the one
read. The file is read once, while arguments are parsed, and a request
does not read it again. A path that is missing, not a regular file, not
JSON, or larger than `--max-message-bytes` is refused then, and the
server does not start. Unknown keys are an error. A `--model` or
`--batching` flag that names the same model or the same batching target
is refused with the file; a flag that does not name that model leaves
the file's settings in place. When `--admin` is enabled, the server may
also start with zero models and load bundles through `LoadBundle`. Each
flag has an environment variable read when the flag is absent
(docs/grpc.md).

One setting is the server's, not a model's: `--max-message-bytes`, the
largest request message gRPC reads, 64 MiB when absent. A request larger
than it is refused by gRPC with `RESOURCE_EXHAUSTED` before it is read,
and carries no `turbo-code`: no turbo call is made for it, and texts have
no session bound that would refuse it first. So is a request whose
frames pass `--max-stream-bytes` in all, 2 GiB when absent, at the frame
that passes it (docs/grpc.md).

A failure in any of these calls stops the server before it is ready. It
logs the call, `turbo_status_name` of the code, the field if the error
names one, and `turbo_error.message`, and exits with a non-zero status.
The server serves `TURBO_TASK_EMBED`, `TURBO_TASK_RERANK`, and
`TURBO_TASK_EXTRACTIVE_QA`. `select` passes the bundle's task to
`turbo_runtime_select`, and a bundle of any other task fails
`turbo_model_load` with `TURBO_E_UNSUPPORTED_TASK`, which stops the
server the same way (Tasks).

Each session also has three `TURBO_PLACE_PINNED` buffers of
`TURBO_DTYPE_I32`, for `ids`, `mask` and `types`, made by
`turbo_buffer_alloc` on the model's context right after
`turbo_session_create`, each shaped `[max_batch, max_seq]` from that
session's `turbo_session_get_info`. They are the session's for its
life and are released with it (Contents).

## Licences at load

The project ships its code under Apache-2.0; the weights a server loads
are the choice of the person who runs it. So every model the server
loads, from `--model bundle=`, `--bundle-dir`, `--config`, a config
reload or `LoadBundle`, and every GLiNER, GLiNER2 and GLiREL package,
is checked before it loads, with or without `--catalog-dir`, and each
licence it names that is not permissive needs a person's yes. A bundle
names the model's licence (`model.license`) and the licence of the data
each head was trained on (`head_provenance[].spdx`); a package names
its `glirel.json` `license`, its encoder's `source_license` and its core
bundle's licences. A permissive licence (docs/zoo.md, licence classes)
needs nothing, so a bundle whose parts are all permissive, every test
bundle among them, loads as before. A head whose `license_class` needs
acceptance while `head_provenance` names no licence for it that needs a
yes is refused by name (`TURBO_E_INVALID_STATE`): there are no terms a
person could accept, so no yes admits it.

If a detected GLiNER, GLiNER2 or GLiREL package passes the metadata
checks but names no licence, the gate asks about `LicenseRef-NoLicence`
before the loader checks the package. Accepting it does not make a
malformed package loadable.

| Licence | What counts as a yes |
|---|---|
| Accept-first: LGPL, CC BY-SA, ODbL, GPL, CC BY-NC, CC BY-NC-SA, `LicenseRef-RestrictedPublic` | The start user's acceptance in the acceptance file (at start), or the request `user`'s (`LoadBundle`): the catalog's, else the zoo home's `acceptances.json`, the file `--model id=` reads without a catalog. `turbo-zoo accept`, `RecordLicenceAcceptance` and `turbo-bundle --accept-terms` record one. |
| Restricted: the zoo's refused class (CC BY-ND, CC BY-NC-ND, `LicenseRef-ResearchOnly`, `-PlatformTerms`, `-NoLicence`, `-Proprietary`, `-Unconfirmed`) and any licence string the zoo does not know | No text the acceptance file can hold, so a yes is given on each start or each load. The zoo still never lists or fetches such a model. |

The server accepts `--catalog-user USER` (or `TURBO_KSERVE_CATALOG_USER`)
with a catalog or with just a zoo home. Without `--catalog-dir`, it looks
for `acceptances.json` under `$TURBO_ZOO_HOME`, else
`$XDG_DATA_HOME/turbo-zoo`, else `$HOME/.local/share/turbo-zoo`, skipping
empty variables. The flag takes precedence over the variable, then the
server falls back to `$USER` or `$USERNAME`. Choosing a user does not
accept terms or enable the catalog service.

Nothing says yes by default, and no variable does: an inherited
environment never accepts terms for anyone.

- `--accept-terms` is the operator's yes for the models the start loads.
  It records each missing accept-first acceptance for the start user
  where there is an acceptance file, and
  admits the rest for this start only. Each admission and record is
  named on stderr. A config reload after the start is checked with it
  off: it records nothing and admits nothing.
- `LoadBundleRequest.accept_licences` is the yes of the person loading:
  each licence it names holds for that load, and nothing is recorded. A
  page asks the person first (docs/demo.md).

A load with a licence still to accept is refused before anything is
loaded, naming each licence, the text to read and how to accept it. At
start the server stops; `LoadBundle` answers `FAILED_PRECONDITION`
(`TURBO_E_INVALID_STATE`) with one `turbo-licence` metadata value per
licence, its identifier percent-encoded (every byte outside
`A-Z a-z 0-9 - . _ ~`), which is what `accept_licences` names. A CI job
or test that serves such a model passes `--accept-terms` (in process,
`Serve.accept_terms`) or `accept_licences`.

## Serving a model by id

`--model id=ID,device=...,sessions=N` names a model by id in place of a
bundle path, as does `id` in a `--config` file's model or in
`TURBO_KSERVE_MODELS`, and the server finds or makes the model's bundle
before it starts (`server/src/catalog/by_id.rs`). The device and
sessions are still required. The id is, in this order:

1. A zoo artifact id or `@`-pinned reference (`<id>`, `<id>@<version>`,
   `<id>@<version>-revision-<YYYY-MM-DD>`, or `<id>@<version>-no-revision`,
   docs/zoo.md) of an encoder bundle entry (`TYPE_ENCODER_BUNDLE`).
   `<id>` and `<id>@<version>` resolve to the latest revision, while
   `-revision-<date>` and `-no-revision` pin that exact release. An
   artifact that is not an encoder bundle is served when the id names no
   model as below and the artifact is a bundle of heads that
   `turbo-train-head assemble` wrote (a `KIND_HEAD` or `KIND_MODEL` entry
   in `FORMAT_SAFETENSORS` whose files include `manifest.json`, such as
   the MASC POS and UD English EWT models), and refused otherwise. Such a
   bundle is named by its zoo id or zoo reference only. An id the index
   refuses is refused naming its licences.
2. A model id, such as `BAAI/bge-small-en-v1.5`, or its last component,
   `bge-small-en-v1.5`: the zoo's encoder bundle of that model when the
   index has one, else the bundle tool's catalogue recipe of it
   (`turbo-bundle catalogue`, docs/bundle.md). A last component two
   models share, or a model the index has two bundles of, is refused,
   naming each; give the whole id or the zoo id. An id that names
   nothing is refused without being repeated, as any refused value is.

The model's name, unless `name` is given, is the id's last component
(with any `@...` version or revision pin stripped).

The zoo index is the catalog's (`--catalog-dir`, `--catalog-index`),
else the built-in index under the zoo home (`$TURBO_ZOO_HOME`, else
`$XDG_DATA_HOME/turbo-zoo`, else `$HOME/.local/share/turbo-zoo`). A zoo
bundle's files are fetched as `InstallModel` fetches them, through the
catalog's store or data directory when it has one, each checked by
size, SHA-256 and SHA-512 before it is written, into the zoo cache at
`artifacts/<id>/` for an original release or
`artifacts/<id>@revision-<date>/` for a dated revision, which is the
bundle directory.

The server seals a catalogue recipe itself only for a static model (the
potion models), whose reference the bundle tool computes in Rust with no
container. When `--catalog-store` is set and the recipe allows
redistribution, the server looks for each pinned upstream file in
`blobs/sha256/<hex>` in that store first.
With `--catalog-data` instead, it uses that layout under `public/` for
permissive recipes and `private/` for other redistributable recipes
(docs/grpc-catalog.md, The data directory). On a miss or a blob that
fails the recipe's SHA-256 check, the server fetches over HTTPS from
the recipe's own address at the commit it pins and keeps the verified
download in the same store. A blob
that fails the check, or an entry the store cannot read as one (a
symlink, a directory, an unreadable file, an S3 error other than 404),
is named in a warning on stderr with the download's address when the
download replaces it, so a corrupt or tampered store does not go
unnoticed; a plain miss warns of nothing. A
`CLASS_LOCAL_ONLY` recipe (non-commercial terms or a restricted-terms
notice) never reads or writes the store and fetches from its upstream
address directly. With a read-only data directory, any recipe that
needs a download is refused. Once every upstream file is verified, the bundle is
staged, referenced, sealed and verified as `turbo-bundle make` does, in
a working directory of its own beside the cache (`.partial.<pid>.<n>`,
removed after), and renamed whole to `bundles/<model>-<sha256>` under the
catalog directory, else the zoo home. While it works the start holds a
lock on `.partial.<pid>.<n>.lock`; a start killed mid-seal leaves its
directory and an unheld lock, and the next seal removes both. Two starts
sealing one recipe at once both serve the bundle renamed first.
`<sha256>` is the recipe's own: the recipe pins every file it
fetches, the weights among them, so other weights or another recipe
never share a directory, and a recipe that leaves a file unpinned is
refused. A recipe pins no file's size, so a start reads at most 1 GiB
of one upstream file (twice the largest a catalogue recipe it seals
fetches) and gives each request an hour, body included. A start that
finds the directory, or loses the rename to another start, holds it to
the recipe and fetches nothing (`turbo_bundle::from_recipe::check`): a
directory itself, not a link; verified as `turbo-bundle verify` does;
its manifest exactly the one sealing the recipe writes (the model id,
source commit, licence and every setting; nothing added, changed or
dropped, only the run records `produced_by` taken as written); its
`files` naming the paths that manifest names, each once, in any order;
and each file the recipe carries listed at the SHA-256 the recipe pins. A directory that fails is refused, naming it and what
failed, and is not fetched over: a valid bundle of another model at the
key is not served. A recipe whose reference
runs in the reference container (every dense encoder and reranker) is
refused before anything is fetched, naming `turbo-bundle make`: make
its bundle once and serve `bundle=PATH`, or import it into a zoo index
(`turbo-zoo import-bundle`) and serve that by id. The light build seals
no recipe; it serves zoo bundles by id.

Before anything is read or fetched, on every start, the model's
licences and terms are checked as docs/licences.md and docs/zoo.md say,
against the catalog's acceptance file (the zoo home's
`acceptances.json`, or the `--catalog-data` directory's) for
`--catalog-user` (`TURBO_KSERVE_CATALOG_USER`), or when omitted for the user
`$USER`, else `$USERNAME`, names. A permissive model needs nothing. A
model whose licence, training data or recipe notice (`notice_terms`)
needs acceptance is refused, naming each missing text, unless that user
accepted it before: with `turbo-zoo accept`, the catalog's
`RecordLicenceAcceptance` or `turbo-bundle --accept-terms`.
`--accept-terms` records each missing acceptance for that user as
`turbo-bundle --accept-terms` does, for an operator who has read the
terms; it has no variable, so an inherited environment never accepts
terms for anyone. A notice with no address to record is admitted only by
`--accept-terms`, on each start. A config reload that adds a model by id
is checked the same way with `--accept-terms` off: it records nothing
and admits no such notice. A refused licence is never fetched, and
a revoked acceptance refuses the next start, cached files or not.

Any failure stops the server before it listens. A second start of the
same configuration finds every file in the cache and makes no request.

## RPCs

| RPC | Answer | From |
|---|---|---|
| `ServerLive` | `live` true | The process is up and answering gRPC. No library call. |
| `ServerReady` | `ready` true when every configured model is ready | `ModelReady` of each. |
| `ModelReady` | `ready` true when the model is loaded, all its sessions are made and it is not down (Readiness) | `turbo_model_load` and every `turbo_session_create` returned `TURBO_OK`, and so did the last pass the server made to check the model, if it made one. |
| `ServerMetadata` | `name` `turboembed`, `version` the string `turbo_version()` returns (`0.1.0 cuda cpu`, say: the version and the linked backends in device order), `extensions` empty | `turbo_version`. |
| `ModelMetadata` | name, versions, platform, inputs, outputs, properties | `turbo_model_get_info`, `turbo_session_get_info`, `turbo_runtime_device_info`, `turbo_runtime_capability`. |
| `ModelInfer` | the vectors, and the run's summary as response parameters | `turbo_embed_write_text` or `turbo_embed_write_tokens`, then `turbo_session_run`, `turbo_result_read` or `turbo_result_buffer`, `turbo_result_get_info`. |

Every other method of the service is answered as in Not served.

A request that names a model the server does not serve, or a
`version` / `model_version` that is neither empty nor that model's
revision, is `TURBO_E_BUNDLE_NOT_FOUND`: the model name is the bundle,
and there is no such bundle here. `ModelReady` answers it the same way
rather than with `ready` false.

## Readiness

The server answers gRPC before it loads anything, so `ServerLive` is
true while bundles are verified and loaded, which for a large artifact
takes as long as hashing its files (docs/bundle.md, Loader rules).

A model is ready only after `turbo_model_load` and every one of its
`turbo_session_create` calls have returned `TURBO_OK`. Until then
`ModelReady` is false, `ServerReady` is false, and `ModelMetadata` and
`ModelInfer` for it are `TURBO_E_INVALID_STATE`: a call made before the
state it needs. Before load the revision is unknown, so `ModelReady`
with any version is false. A client polls `ModelReady` until it is true rather
than retrying `ModelInfer` on that status. Once ready, a model stays
ready until it is unloaded (`UnloadBundle`, admin-gated), a config
reload drops it, it is down (below), the server starts draining, or the
server stops. A
reload that replaces it keeps it ready: the new load is swapped in only
once it is made and warmed, and `ModelMetadata` then names its revision
(docs/grpc.md, Reloading the config file). The same holds for a GLiNER, GLiNER2 or GLiREL package; its version is
its package revision. `ModelMetadata` returns that revision, the encoder
sequence limit, and placement matching `Capabilities`. Its tensor lists
are empty because these packages run through `AnalyzeDocumentProgressive`.
For GLiNER, request `turbo:gliner` with `model` and `open_span` entity
labels to receive entity spans and extraction decisions. For GLiNER2 or GLiREL,
request `turbo:zero-shot-relations` with `relation_model`, `relations`
labels, and an entity-producing step to receive labeled relation edges
with scores.

The server also serves `grpc.health.v1.Health` (`Check` and `Watch`),
mapping `SERVING` to the same state as `ServerReady` (or `ModelReady`
when `service` names a served bundle) and `NOT_SERVING` before load,
during drain and while a model is down.

`turbo-kserve health` checks that service and exits zero only on
`SERVING`. For TLS, pass `--tls-ca certs/server-ca.pem`; for mTLS, also
pass `--tls-cert certs/client.pem --tls-key certs/client.key`. Use
`--tls-name localhost` when the certificate name differs from the dialed
IP address. The equivalent variables are `TURBO_KSERVE_HEALTH_TLS_CA`,
`TURBO_KSERVE_HEALTH_TLS_CERT`, `TURBO_KSERVE_HEALTH_TLS_KEY` and
`TURBO_KSERVE_HEALTH_TLS_NAME`; flags take precedence. The existing
`--timeout-ms` includes the TLS handshake. The certificate chain and
server name are always verified. Client credentials are separate from
the server's listener certificate and key; they are not inferred from
listener settings. The build must enable the server's `tls` feature.

### A model that is down

A forward pass that fails is the error of its own call and changes no
health answer. The next call runs. Whether the device still answers is
what the server then finds out itself: every five seconds it looks for
models whose last pass failed, and runs one short input of its own on
each session of such a model, a package's encoder sessions included. A
call that gave its session back before any pass counts the same: a device
can fail as it takes a call's inputs. When the probe text exceeds an
embedding session's capacity, the server runs one unmasked token on
that session. This also lets a short session warm up during reload.

- If every session passes, nothing more happens.
- If one fails, the model is down. `ModelReady` and `ServerReady` are
  false, `grpc.health.v1.Health` answers `NOT_SERVING` for the model and
  for the server, `/readyz` answers 503, and one line on stderr names the
  model and the error. The server repeats its own pass in later rounds.
  Once every session passes, the model is ready again and the answers
  turn back. Nothing has to be restarted for that.

A model that is down still takes calls: each runs, or fails with the
device's own error. No other model's `ModelReady` changes.

A device that does not answer at all takes long to fail
([hailo.md](hailo.md) has the times for a Hailo). That delays the health
answers, and other models on that device wait meanwhile. So after an own
pass that failed, the server leaves the model alone for four times as long
as the pass took, or until a call to it succeeds and the calls after that
one do too.

The server's own pass takes a session as soon as the call that has it is
done, ahead of the calls that wait. A `ModelInfer` that finds no other
session idle meanwhile is refused with `TURBO_E_BUSY` or waits, as it
would for another call (Concurrency). The pass is in none of the model's
series on `/metrics`.

## Metadata

`ModelMetadataResponse`:

| Field | Value |
|---|---|
| `name` | The model name. |
| `versions` | One entry, the package revision for GLiNER, GLiNER2 and GLiREL, or `turbo_model_info.revision` for other bundles. |
| `platform` | Empty. The protocol's platform names are a fixed list of other frameworks' formats, and the header reports no artifact format. |
| `inputs` | Empty for GLiNER, GLiNER2 and GLiREL. For embedding models, `texts` BYTES `[-1]`; `ids` INT32 `[-1, -1]`; `mask` INT32 `[-1, -1]`; `types` INT32 `[-1, -1]`; `int8_ranges` FP32 `[2, -1]`. A request uses `texts` alone, or `ids` and `mask` with `types` optional, with `int8_ranges` beside either (Inference). |
| `outputs` | Empty for GLiNER, GLiNER2 and GLiREL. For embedding models, `vectors` FP32 `[-1, -1]`, `vectors_int8` INT8 `[-1, -1]` and `vectors_ubinary` UINT8 `[-1, -1]`. The second extent is `dim`, or the request's `output_dim`: one of `model_info.output_dims` (for packed bits, its bytes). A request's `quantization` makes `vectors` INT8 or UINT8 instead; metadata names one datatype per tensor, so it lists the default. A request names any of the three to get them from one run (Output). |
| `properties` | Below. |

The properties are the header's facts about the model on its device,
keyed by struct and field, the struct named without its `turbo_`
prefix. Integers are decimal, enum values are constant names without
`TURBO_`, floats are the shortest decimal that reads back as the same
`float`, and strings are the struct's, up to its NUL. An enum value the
header has no constant for (`capability.dtype` 0, say) is written in
decimal.

| Key | Source |
|---|---|
| `model_info.<field>` | `turbo_model_get_info`: `task`, `dim`, `pooling`, `normalize`, `max_seq`, `max_batch`, `dtype`, `model_id`, `revision`, `manifest_sha256`, `artifact_sha256`, `tokenizer_sha256`, `prefix_query`, `prefix_document`, `license`, `license_class`, `output_dims_count`, and `output_dims`: the first `output_dims_count` entries, ascending, in decimal separated by `,`, empty when there are none. These and `dim` are every `output_dim` a request may name. |
| `tokenizer_info.max_seq` | Default token budget for an embedding text row, also reported by `Capabilities` as `truncate_limit`. For static embeddings this is `static_embedding.max_length`. Omitted for tasks without embedding text rows. |
| `session_info.<field>` | `turbo_session_get_info` of the model's first session (all are made alike): `max_batch`, `max_seq`, `precision`, `compute_dtype`. |
| `device_info.<field>` | `turbo_runtime_device_info` of the model's device: `kind`, `ordinal`, `unified_memory`, `memory_total`, `arch`, `name`, `vendor`, `backend`, `runtime_version`, `driver_version`. |
| `capability.<field>` | `turbo_runtime_capability` for the model's device, `turbo_model_info.task` and the sessions' `precision`: `status`, `dtype`, `options_honored`, `cosine_floor`, `speed_ratio`, `benchmark`, `reason`. |
| `execution.<field>`, `execution.parts.<stage>` | GLiNER, GLiNER2 and GLiREL packages: `backend`, `kind`, `ordinal`, `device_name`, `precision`, `compute_dtype`, and per-stage `encoder`, `recurrent`, and `heads` placement (`<backend>:<ordinal>`). |

A GLiNER, GLiNER2 or GLiREL package reports fewer keys, since `ModelInfer`
does not serve it: `model_info.task`, `model_id`, `revision`,
`manifest_sha256` and `max_seq`; the four `session_info` keys;
`device_info.backend`, `kind`, `ordinal` and `name`; and the
`execution` keys. It reports no `capability` or `tokenizer_info` key and
no other `model_info` or `device_info` field, and all of its keys are
fixed when the package loads. Its `model_info.task` is `TASK_OPEN_SPAN`
for GLiNER and `TASK_RELATION` for GLiNER2 and GLiREL, the names `Capabilities`
gives these tasks; the header has no constant for either.
`model_info.max_seq` reports the package's own limit,
`session_info.max_seq` reports the core encoder session's sequence limit
or the native CPU encoder's limit. `session_info.max_batch` reports the
rows a GLiNER core encoder session takes in one run, which is the
configuration's `max_batch` and 1 when that is 0; it is 1 for GLiNER2, GLiREL
and the native CPU encoder.
`model_info.manifest_sha256` carries the package identity digest.
For GLiNER with a core bundle it combines the package manifest and core
bundle manifest digests. For GLiNER2 it is the SHA-256 of the
checkpoint's `model.safetensors`, and for GLiREL it is `glirel.json`'s
checkpoint `sha256`. The enum values under `execution`
are the `BundleExecution` names
(`DEVICE_BACKEND_CUDA`, `DEVICE_KIND_GPU`, `PRECISION_MODEL`,
`DTYPE_F32`), while `device_info.backend` and `device_info.kind` keep
the header's (`cuda`, `DEVICE_GPU`).

`options_honored` is the bit mask as a decimal integer: bit (i-1) is
field i of `turbo_embed_options` (Parameters). `memory_free` is left
out; it is a reading of the moment, not a fact about the model. The
server reads these for inference bundles on each call, except `session_info`, which the header
fixes at `turbo_session_create`: it is read once at load, so a held
session is never asked.

## Inference

One `ModelInfer` is one write, one run and one read on one session. The
server never splits a request across runs or sessions, never joins
requests into one run, and never routes a request to a session by its
size.

### Inputs

The input tensors a request carries choose the write function. Tensor
names are the header's parameter and field names.

| Inputs | Datatype, shape | Call |
|---|---|---|
| `texts` | BYTES `[batch]` | `turbo_embed_write_text(s, texts, count = batch, opts)`, each element one `turbo_text` |
| `ids`, `mask`, and optionally `types` | INT32 `[batch, seq]` each, the same shape | `turbo_embed_write_tokens(s, batch, opts)`, with `turbo_token_batch` `batch`, `seq`, `row_stride` 0, and `ids`, `mask`, `types` pointing at the tensors; `types` absent is `types` NULL, all zero |
| `int8_ranges`, optional beside either set | FP32 `[2, width]` | `turbo_embed_options.int8_ranges` (field 8): each dimension's minimum, then each one's maximum, for `quantization` `QUANTIZE_INT8` (Parameters), or the requested output `vectors_int8` (Output). The server copies it into memory of its own; its width must be the request's `output_dim`, or `dim` when that is 0, else `TURBO_E_INVALID_ARGUMENT` naming field 8 before the library reads it. Typed in `fp32_contents`, raw as little-endian f32, 8 × width bytes. Given without `QUANTIZE_INT8`, or absent with it, is the library's `TURBO_E_INVALID_ARGUMENT` naming field 8. With requested outputs the server refuses it in the same words, but later: the width before the write, and presence and values once the write returns (Several outputs from one run). |

Any other set of inputs, a name given twice, or another datatype (INT64
ids, say) is `TURBO_E_INVALID_ARGUMENT`; nothing is converted. A shape
of the wrong rank, a negative extent, `mask` or `types` shaped unlike
`ids`, contents whose element count is not the shape's product, or, for
raw contents, a byte count other than 4 × batch × seq is
`TURBO_E_INVALID_SHAPE`. An extent larger than a `uint32_t` holds is
`TURBO_E_INVALID_SHAPE`.

The server checks only what it must to build the call. What the header
checks, the library checks: UTF-8 (`TURBO_E_INVALID_UTF8`), the batch
and sequence limits (`TURBO_E_CAPACITY`), a row with no mask entry of 1,
ids outside the vocabulary, and every option.

### Contents

A request carries all of its inputs as `raw_input_contents`, one entry
per input in the order of `inputs`, or all of them as typed `contents`.
Both in one request, or a count of raw entries other than the number of
inputs, is `TURBO_E_INVALID_ARGUMENT`.

| Input | Typed | Raw |
|---|---|---|
| `texts` | `bytes_contents`, one element per text | Each element a 4-byte little-endian unsigned length followed by that many bytes, back to back, with nothing left over. The protocol leaves the raw BYTES layout open; this is the one its common clients write. A malformed entry is `TURBO_E_INVALID_ARGUMENT`. |
| `ids`, `mask`, `types` | `int_contents` | Little-endian int32, row-major, 4 × batch × seq bytes. |
| `int8_ranges` | `fp32_contents` | Little-endian f32, row-major, 8 × width bytes. |

Contents in any other typed field are `TURBO_E_INVALID_ARGUMENT`.

Copies. Exactly one copy is the server's: raw INT32 contents are copied
into the held session's `TURBO_PLACE_PINNED` buffers (Serving a
bundle), found with `turbo_buffer_host_ptr`, packed `[batch, seq]` from
the start of each, and `turbo_token_batch` points there with
`row_stride` 0. That copy cannot be avoided: a protobuf `bytes` field
has no alignment for `int32_t`. The buffers are page-locked, so on a
device with its own memory the rows go straight to the device, with no
second copy through the session's staging memory as pageable rows
would take; on a CPU, PINNED is host memory (`TURBO_PLACE_PINNED`). A
raw input larger than its buffer (`batch` over the session's
`max_batch` or `seq` over its `max_seq`) is not copied, and the answer
is `TURBO_E_CAPACITY`, what `turbo_embed_write_tokens` gives that shape.
This refusal is the server's own, made before the call, with
`turbo-field` 0; a request that is both oversized and carries a refused
option is told CAPACITY here, where the library would name the option
first.

Nothing else is copied by the server. Each `turbo_text` points into the
request's own bytes, typed or raw; typed `int_contents` are already
`int32_t` arrays once protobuf has parsed them, and `turbo_token_batch`
points at them. What the library does with the rows after that is the
header's (`turbo_token_batch`).

### Output

One output tensor, `vectors`, datatype FP32, shape `[batch, dim]` from
`turbo_result_info.batch` and `.dim` (for packed bits, below,
`[batch, (dim + 7) / 8]`), in `raw_output_contents[0]`: the
`turbo_result_info.bytes` bytes of the result, little-endian, row-major,
exactly as the library gives them. The block is the one the header
describes above `turbo_result_read`; `vectors` is its name on the wire
only. The server does not normalize, cut,
reorder, round or convert them. The response always uses
`raw_output_contents`; `contents` is never set.

`turbo_result_info.dtype` names the datatype: F32, or as the request's
`quantization` says, `DTYPE_I8` INT8 (int8 codes, `[batch, dim]`) or
`DTYPE_U8` UINT8 (packed sign bits, `[batch, (dim + 7) / 8]`, while the
`dim` response parameter still counts dimensions). The codes are
turbo.h's `TURBO_QUANTIZE_*` layout, sentence-transformers'
(docs/embeddings.md). Were it another, the datatype would be its name in
the protocol (`DTYPE_F16` FP16, `DTYPE_BF16` BF16, `DTYPE_I32` INT32),
never a conversion. BF16
is the proto's own name for it, from the note on `raw_input_contents`.
A result dtype with no protocol name is `TURBO_E_INTERNAL`.

Where the vectors are decides how they reach the wire. The protobuf
encoder copies every `bytes` field into the frame it sends; that copy
is the only one on the way out.

- `turbo_result_info.placement` `TURBO_PLACE_HOST`, `TURBO_PLACE_PINNED`
  or `TURBO_PLACE_SHARED`: the server takes `turbo_result_buffer` and
  `turbo_buffer_host_ptr`, and the encoder reads `raw_output_contents[0]`
  from that memory in place. The buffer is released after encoding.
- `TURBO_PLACE_DEVICE`: `turbo_result_read` writes the vectors into the
  message's bytes; that read is the download, counted in `d2h_bytes`.
  The encoder's copy into the frame follows as above.

Either way the result, and its buffer, are released once the response
is encoded, and only then is the session free again.

A float result holding a NaN or an infinity is never sent: the core
refuses the run, and the call fails `TURBO_E_INTERNAL`, naming the first
row and dimension that is not finite.

`outputs` in the request may be empty, meaning `vectors`, or name each
of `vectors`, `vectors_int8` and `vectors_ubinary` at most once, in any
order. Another name, a name given twice, or a requested output with
parameters is `TURBO_E_INVALID_ARGUMENT`.

#### Several outputs from one run

A request that names `vectors_int8` or `vectors_ubinary` gets every
output it names from one encoder run, in the order it names them: an
indexer that keeps packed bits for first-stage search and floats for
rescoring pays one forward pass, not two.

| Requested output | Datatype, shape | Bytes |
|---|---|---|
| `vectors` | FP32 `[batch, dim]` | the run's vectors, as for a request that names none |
| `vectors_int8` | INT8 `[batch, dim]` | their int8 codes by the request's `int8_ranges`, as `QUANTIZE_INT8` gives them |
| `vectors_ubinary` | UINT8 `[batch, (dim + 7) / 8]` | their packed sign bits, as `QUANTIZE_UBINARY` gives them |

The write is F32, so the request's `quantization` is absent,
`QUANTIZE_MODEL` or `QUANTIZE_NONE`; any other is
`TURBO_E_INVALID_ARGUMENT` naming field 7. The server makes each code
output from the run's F32 vectors with the core's own quantizer
(`core/src/quantize.rs`): the function the session codes with on the
host, and the one every backend's `buffer_quantize` kernel matches bit for
bit. Each output is therefore byte for byte what a one-output request
with that `quantization` answers, and `server/tests/infer_quantized.rs`
holds it to that. `int8_ranges` is given exactly when `vectors_int8` is
named, and is refused in the words used for `QUANTIZE_INT8` (Inputs), at
a later point. The library checks its table among its options, before
the write's own checks; the server checks the table's width before the
write and its presence and values after the write returns, before the
run. So a request with a second fault that the write finds (`max_tokens`
leaving no room, field 2; more texts than `max_batch`; a text over
`max_seq` with `TRUNCATE_NONE`; a text with no tokens) is refused for
that fault, where the matching `QUANTIZE_INT8` request names field 8.
The forward pass never runs for either. The response
parameters are the F32 run's, as for `vectors` alone (`dtype` `DTYPE_F32`,
`bytes` the F32 rows, `zero_rows` present). On a model with request
batching (grpc.md, Request batching), a text request joins the F32 batch
of its options and codes only its own rows from the shared result.

The response's `model_name` is the model name, `model_version` the
revision, and `id` the request's `id`.

### Response parameters

The response's `parameters` are the scalar fields of
`turbo_result_info`, read with `turbo_result_get_info` after the vectors
are read, so `d2h_bytes` includes that read. Integers are `int64_param`,
enum values and strings `string_param` as in Metadata. A `uint64_t`
counter above the largest `int64_t` is clamped to it.

| Parameter | Field |
|---|---|
| `task`, `batch`, `dim`, `dtype`, `compute_dtype`, `placement`, `device` | the same |
| `bytes`, `h2d_bytes`, `d2h_bytes`, `host_allocs`, `device_allocs` | the same |
| `backend`, `arch`, `runtime_version`, `manifest_sha256`, `artifact_sha256`, `tokenizer_sha256` | the same |
| `stage_count` | the same |
| `input_tokens` | `TASK_EMBED` and `TASK_RERANK`: the tokens the request gave the model, in all. For a `TASK_EMBED` text request, the tokens each row kept after any cut at the token limit, template special tokens and any prompt prefix included (`turbo_session_row_tokens`); for a token request, the positions its `mask` keeps. For `TASK_RERANK`, the sum over the request's pairs of `turbo_session_pair_tokens`: every window of a pair, each holding the pair template's special tokens, the query as kept under `query_tokens` and a slice of the passage, so a passage longer than one window counts the query and the special tokens once in each window, and with a `stride` the overlapping tokens in each too. A request batched with others (Request batching) answers its own pairs' sum. Present in every successful `TASK_EMBED` and `TASK_RERANK` response. The usage an HTTP/JSON embeddings answer reports ([http-json.md](http-json.md)). |
| `truncated_rows` | `TASK_EMBED` text requests only: how many rows were cut at the session's token limit (`turbo_session_row_tokens`); absent for token requests, whose rows are the caller's own |
| `empty_rows` | Number of rows that retain zero tokens after tokenization, including any template special tokens in the token count. Present in every successful `TASK_EMBED` text response, including when the count is 0. Static models produce a zero vector for such rows before output quantization, even with `NORMALIZE_L2`. An encoder accepts a row with only special tokens and returns `INVALID_ARGUMENT` if a row retains zero tokens. Absent for token requests. |
| `zero_rows` | Number of rows whose returned FP32 values are all zero, including either sign of zero. Present in every successful FP32 `TASK_EMBED` response for text or token inputs, including when the count is 0. On static models this includes rows with no retained tokens and rows made up of tokens with zero table vectors. Absent for `QUANTIZE_INT8` and `QUANTIZE_UBINARY`. |
| `query_tokens` | `TASK_RERANK` only: query tokens kept, counted without special tokens (`turbo_session_row_tokens`); sent only when every pair's query kept the same count and the same `query_tokens_seen`, so a request whose pairs carry different queries may leave it out |
| `query_tokens_seen` | `TASK_RERANK` only: query tokens in the whole query, without special tokens; sent with `query_tokens` and only when known |
| `truncated_query` | `TASK_RERANK` only: `bool_param`, true when any pair's query was cut at its token budget |
| `stage.<stage>` | `stage[i]` for each i below `stage_count`, keyed by the task's stage constant without `TURBO_` (`stage.EMBED_STAGE_TOKENIZE`), valued by the `TURBO_STAGE_*` constant without `TURBO_` (`STAGE_HOST`) |

## Parameters

A request's `parameters` are the fields of `turbo_embed_options`, by
their header names, and nothing else. The server fills one
`turbo_embed_options` with `struct_size` set and every field 0, sets the
fields the request names, and passes it to the write. A field the
request leaves out stays 0, which the header defines as what the bundle
says; the server has no default of its own.

| Parameter | Field | Type | Meaning | Absent |
|---|---|---|---|---|
| `truncate` | 1 | `string_param`: `TRUNCATE_MODEL`, `TRUNCATE_NONE`, `TRUNCATE_RIGHT`, `TRUNCATE_LEFT` | How a text longer than the token budget is cut; `TRUNCATE_NONE`: too long is `TURBO_E_CAPACITY`. Texts only. | `TRUNCATE_MODEL`: the bundle's `tokenizer.truncation`. |
| `max_tokens` | 2 | `int64_param`, 0 to 4294967295 | Token budget per row, specials included. Above the session's `max_seq` is `TURBO_E_CAPACITY`. For token rows it is checked, not applied: a row longer through its last mask entry of 1 is `TURBO_E_CAPACITY`. | 0: texts use the budget in `tokenizer_info.max_seq`; token rows are not checked. |
| `prompt_role` | 3 | `string_param`: `PROMPT_NONE`, `PROMPT_QUERY`, `PROMPT_DOCUMENT` | Prepend the bundle's query or document prefix. Texts only. | `PROMPT_NONE`: no prefix. |
| `normalize` | 4 | `string_param`: `NORMALIZE_MODEL`, `NORMALIZE_NONE`, `NORMALIZE_L2` | Normalization of each vector. | `NORMALIZE_MODEL`: the bundle's `embed.normalize`. |
| `pooling` | 5 | `string_param`: `POOLING_MODEL`, `POOLING_MEAN`, `POOLING_CLS`, `POOLING_LAST` | How token states become one vector. | `POOLING_MODEL`: the bundle's `embed.pooling`. |
| `output_dim` | 6 | `int64_param`, 0 to 4294967295 | Keep the first `output_dim` values of each vector, cut before normalize. Above `dim` is `TURBO_E_INVALID_ARGUMENT` naming field 6; neither `dim` nor one of `model_info.output_dims` is `TURBO_E_UNSUPPORTED_OPTION` naming field 6. | 0: what the bundle says, the full `dim`. |
| `quantization` | 7 | `string_param`: `QUANTIZE_MODEL`, `QUANTIZE_NONE`, `QUANTIZE_INT8`, `QUANTIZE_UBINARY` | Return each vector, after the cut and normalize, as F32, int8 codes or packed sign bits (Output). `QUANTIZE_INT8` needs the `int8_ranges` input (Inputs), field 8, which is an input tensor rather than a parameter. | `QUANTIZE_MODEL`: F32. |

For rows given as tokens, `truncate` and `prompt_role` other than their
0 value are `TURBO_E_INVALID_ARGUMENT` naming the field, from
`turbo_embed_write_tokens`: the rows are already cut.

The server refuses, before any library call:

- a parameter name that is not a field above: `TURBO_E_INVALID_ARGUMENT`,
  field 0, the message naming it;
- a value of another `InferParameter` type (`bool_param`,
  `double_param`, `uint64_param`, or a number as a string):
  `TURBO_E_INVALID_ARGUMENT` naming the field;
- a number outside 0 to 4294967295: `TURBO_E_INVALID_ARGUMENT` naming
  the field;
- a string that is not one of that field's constants, including another
  field's constant, a lower-case spelling, or the name with its `TURBO_`
  prefix: `TURBO_E_INVALID_ENUM`, the message naming the field and the
  value.

Whether the model on this device honors an option is the library's to
say. An option it cannot honor fails the write with
`TURBO_E_UNSUPPORTED_OPTION` and `turbo_error.field` naming it, and the
server answers that, mapped as in Errors. The server does not consult
`capability.options_honored` to refuse or drop anything itself; it
publishes it so a client can look before asking.

Input tensor `parameters` and requested output `parameters` are not
defined here; any is `TURBO_E_INVALID_ARGUMENT`.

## Batch and sequence limits

The limits are the session's, `turbo_session_info.max_batch` and
`max_seq`, as published under `session_info` in the model's properties.
They come from the configuration's `max_batch` and `max_seq`, 0 being
the model's `turbo_model_info` values.

| Request | Answer |
|---|---|
| More texts, or more token rows, than `max_batch` | `TURBO_E_CAPACITY` from the write. The server does not split it. |
| Token rows with `seq` above `max_seq` | `TURBO_E_CAPACITY` from `turbo_embed_write_tokens`. Nothing is cut. |
| A text whose tokens exceed the budget | Cut only as `truncate` says. `TRUNCATE_MODEL` uses the bundle's truncation rule and the default budget in `tokenizer_info.max_seq` when `max_tokens` is 0; a row that fits the model but not the session (a fixed-shape artifact's smaller `max_seq`) is `TURBO_E_CAPACITY`, never cut differently on one device (docs/bundle.md, docs/conformance.md). `TRUNCATE_NONE`: `TURBO_E_CAPACITY`. |
| A token row longer than `max_tokens` through its last mask entry of 1 | `TURBO_E_CAPACITY`. Nothing is cut. |
| `max_tokens` above `max_seq` | `TURBO_E_CAPACITY`. |

## Concurrency

Each model has the configured number of sessions, made at load. The
model, context and runtime are shared by all of them; the header allows
that from any thread, and a precision that needs a converted copy of the
weights makes one copy, shared by every session of the model.

A `ModelInfer` takes an idle session of its model and holds it from the
write until the response is written and the result, and any buffer from
`turbo_result_buffer`, are released; the header keeps a session busy
until then. When every session of the model is held, the request is
answered at once with `TURBO_E_BUSY`, the status the header gives a call
on a busy session. The server keeps no queue and does not wait.
Two settings change that, both described in docs/grpc.md: a call with
`x-turbo-priority` waits in its lane's session queue, and a model with
`--batching` gathers the text and rerank calls that arrive together
into one forward pass, each answered with its own rows and a copy of
its bytes (Request batching).

A request is checked (inputs, contents, parameters) before a session is
taken; only a request the server would send to the library is told
`TURBO_E_BUSY`. The raw-contents `TURBO_E_CAPACITY` refusal (Contents)
is made against the sessions' limits before one is taken, so it too
comes before `TURBO_E_BUSY`.

The header has no way to stop a run. A request whose client cancels,
or whose deadline passes, during a run keeps its session until the run
ends and the result is released; the answer is then dropped.

`ModelReady`, `ServerReady`, `ServerLive`, `ServerMetadata` and
`ModelMetadata` take no session and are never `TURBO_E_BUSY`.

## Errors

Every error the server answers is a turbo status code, except a message
over `--max-message-bytes` or a request over `--max-stream-bytes`
(Serving a bundle). The gRPC status
code is from the table; the status message is

```
<turbo_status_name(code)>: <message>
<turbo_status_name(code)> field <n> (<name>): <message>
```

`turbo_status_name` giving the constant's name as the header spells it
(`TURBO_E_CAPACITY`), the second form when `turbo_error.field` is not 0, `<name>` being the
field's header name in the struct the call took: `turbo_embed_options`
for a write, `turbo_session_desc` for `turbo_session_create`.
`<message>` is `turbo_error.message`, or for a refusal the server makes
itself, one line saying what in the request was refused. The trailing
metadata carries `turbo-code`, the status code in decimal, and
`turbo-field`, the field number, 0 when none.

| Turbo status | Code | gRPC status | When it reaches a client |
|---|---|---|---|
| `TURBO_E_INVALID_ARGUMENT` | 256 | `INVALID_ARGUMENT` | A bad request: inputs, contents, parameters. |
| `TURBO_E_INVALID_STRUCT_SIZE` | 257 | `INTERNAL` | Never, unless the server is wrong. |
| `TURBO_E_INVALID_UTF8` | 258 | `INVALID_ARGUMENT` | A text that is not UTF-8. |
| `TURBO_E_INVALID_HANDLE` | 259 | `INTERNAL` | Never, unless the server is wrong. |
| `TURBO_E_INVALID_SHAPE` | 260 | `INVALID_ARGUMENT` | A tensor's shape or element count. |
| `TURBO_E_INVALID_STATE` | 261 | `FAILED_PRECONDITION` | The model is not loaded yet; poll `ModelReady` (Readiness). |
| `TURBO_E_INVALID_ENUM` | 262 | `INVALID_ARGUMENT` | A parameter value that is no constant of its field. |
| `TURBO_E_UNSUPPORTED` | 512 | `UNIMPLEMENTED` | This device cannot do what was asked. |
| `TURBO_E_UNSUPPORTED_OPTION` | 513 | `UNIMPLEMENTED` | An option this model on this device does not honor, the field named. |
| `TURBO_E_UNSUPPORTED_TASK` | 514 | `UNIMPLEMENTED` | A task the model or device does not offer. |
| `TURBO_E_OUT_OF_MEMORY` | 768 | `RESOURCE_EXHAUSTED` | Host or device memory ran out. |
| `TURBO_E_BUSY` | 769 | `UNAVAILABLE` | Every session of the model is held. |
| `TURBO_E_CAPACITY` | 771 | `OUT_OF_RANGE` | Over the session's `max_batch` or `max_seq`, over `max_tokens`, or `TRUNCATE_NONE` on a text too long. |
| `TURBO_E_DEVICE_NOT_FOUND` | 1024 | `FAILED_PRECONDITION` | At startup only. |
| `TURBO_E_DEVICE_UNAVAILABLE` | 1025 | `UNAVAILABLE` | At startup only. |
| `TURBO_E_RUNTIME` | 1026 | `INTERNAL` | The vendor runtime failed; the message has its text. |
| `TURBO_E_BUNDLE_NOT_FOUND` | 1280 | `NOT_FOUND` | A model name or version the server does not serve. |
| `TURBO_E_BUNDLE_INVALID` | 1281 | `FAILED_PRECONDITION` | At startup only. |
| `TURBO_E_BUNDLE_INTEGRITY` | 1282 | `DATA_LOSS` | At startup only. |
| `TURBO_E_BUNDLE_NO_ARTIFACT` | 1283 | `FAILED_PRECONDITION` | At startup only. |
| `TURBO_E_INTERNAL` | 1536 | `INTERNAL` | A bug in the library. |
| `TURBO_E_PANIC` | 1537 | `INTERNAL` | Caught at the language boundary. |
| any other | | `UNKNOWN` | A code this table does not have; `turbo_status_name` gives `TURBO_E_UNKNOWN`, and `turbo-code` carries the number. |

`TURBO_OK` is `OK`. "At startup only" codes come from loading, which
stops the server (Serving a bundle); the table gives them so the mapping
is total.

`UNSUPPORTED_OPTION` is `UNIMPLEMENTED` rather than `INVALID_ARGUMENT`
because the same request is valid for another model or device: this
service does not do it, and retrying it here will not help. `CAPACITY`
is `OUT_OF_RANGE` because the request is well formed and only its size
is past a limit the server publishes (`session_info.max_batch`,
`session_info.max_seq`): a smaller request succeeds, the same one never
does. `BUSY` is `UNAVAILABLE`, the one a client may retry as it is.
`INVALID_STATE` is `FAILED_PRECONDITION`: a client polls `ModelReady`
rather than retrying the call.

## Tasks

The server serves the three tasks the header defines: `TURBO_TASK_EMBED`,
`TURBO_TASK_RERANK`, and `TURBO_TASK_EXTRACTIVE_QA`. A bundle of any
other task is refused at startup (or on `LoadBundle`) with
`TURBO_E_UNSUPPORTED_TASK`.

### Rerank (`TURBO_TASK_RERANK`)

- `ModelMetadata`: inputs `query` (`BYTES`, `[-1]`) and `passages`
  (`BYTES`, `[-1]`), output `scores` (`FP32`, `[-1, 1]`), plus
  `model_info.rerank_query_tokens` and `model_info.rerank_pair_template`
  (`PAIR_BERT` or `PAIR_ROBERTA`).
- `ModelInfer`: accepts `query` (`[batch]` or `[1]` broadcast across
  `passages`) + `passages` (or `passage`) of `BYTES` `[batch]`, or
  `pairs` of `BYTES` `[batch, 2]`, in `bytes_contents` or
  `raw_input_contents`. Parameters are `turbo_rerank_options` fields:
  `query_tokens` (field 1), `max_tokens` (field 2), and `stride`
  (field 3), each an `int64_param`. Runs `turbo_rerank_write_pairs` and
  `turbo_session_run`, returning `[batch, 1]` FP32 relevance logits in
  `raw_output_contents[0]` and `stage.RERANK_STAGE_*` placements, with
  `input_tokens` and the query counts (Response parameters).

### Extractive QA (`TURBO_TASK_EXTRACTIVE_QA`)

- `ModelMetadata`: inputs `question` (`BYTES`, `[1]`) and `context`
  (`BYTES`, `[1]`), outputs `spans` (`INT32`, `[-1, 2]`), `scores`
  (`FP64`, `[-1]`), and `probabilities` (`FP64`, `[-1]`).
- `ModelInfer`: accepts one `[1]` `question` and `[1]` `context` of
  UTF-8 `BYTES`. Parameters are `max_answer_tokens` (field 1,
  `int64_param`), `top_k` (field 2, `int64_param`), `null_threshold`
  (field 3, `double_param`), and `non_overlapping` (field 4,
  `bool_param`). Encodes joint question/context windows on the session's
  token-range path, projects token hidden states through the 2-label
  span classifier head, and returns UTF-8 byte spans `[k, 2]` with scores
  and calibrated probabilities plus response parameters `abstained`
  (`bool_param`), `null_score` (`double_param`), and `null_probability`
  (`double_param`).

### Growing a task

The header grows a task by one rule: a task number `TURBO_TASK_<TASK>`,
an options struct `turbo_<task>_options`, one `turbo_<task>_write_<input>`
per input shape, `turbo_<task>_read_<what>` only when the output is not
one `[batch, dim]` block, and model facts at the end of
`turbo_model_info`. The mapping grows with it, by the rules above:

- `turbo_model_info.task` of the loaded bundle chooses the task; the
  model's metadata lists that task's inputs and outputs.
- Parameters are the fields of `turbo_<task>_options` by their header
  names, 0 when absent, with the same refusals.
- Each `turbo_<task>_write_<input>` is one input set, its tensors named
  after its parameters or fields.
- A `[batch, dim]` output is one tensor as in Output; each
  `turbo_<task>_read_<what>` is one more.
- New model facts join the `model_info` properties.

Any other task is mapped in this document when the header defines it,
and not before. Until then its bundles are refused as above.

## Not served

The server implements the six RPCs above. What the protocol, or
extensions servers commonly add to it, has beyond the library is
answered as follows.

| Protocol | Answer |
|---|---|
| Any method not in `GRPCInferenceService` (repository load and unload, streaming inference, shared-memory registration, statistics, trace, logging) | `UNIMPLEMENTED`, from gRPC: this service does not register them. Loading and unloading a bundle while serving lives in the analysis service beside this one, behind its `--admin` flag and off by default (docs/grpc-analysis.md). |
| `grpc.health.v1.Health` | Served (`Check` and `Watch`): `SERVING` when ready and not draining, `NOT_SERVING` before load, during drain and while a model is down (Readiness). |
| `ServerMetadataResponse.extensions` | Empty: no extension is implemented. |
| More than one version of a model | One: the revision. |
| Typed output `contents` | Not used; outputs are always raw. |
| Datatypes other than BYTES for `texts` and INT32 for `ids`, `mask`, `types` | `TURBO_E_INVALID_ARGUMENT`. |
| Request parameters other than `turbo_embed_options` fields (priority, timeout, sequence or classification parameters) | `TURBO_E_INVALID_ARGUMENT`. |
| Input and requested-output tensor parameters | `TURBO_E_INVALID_ARGUMENT`. |
| Per-request device, precision or session shape | Not in a request; set per model (Serving a bundle). |
| Tokenizing without embedding (`turbo_tokenizer_encode`, `turbo_tokenizer_count`) | No RPC; the protocol has none. |
| `platform` | Empty (Metadata). |
