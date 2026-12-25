# Metrics

`turbo-kserve` serves its metrics on `GET /metrics` of a separate HTTP
listener when it is given `--metrics-listen ADDR:PORT`
(`TURBO_KSERVE_METRICS_LISTEN`). The listener is plaintext and
unauthenticated, even when the gRPC listener uses TLS: bind it to
loopback or a trusted internal interface. Without the flag nothing is
served.

```sh
turbo-kserve --listen 0.0.0.0:8001 --metrics-listen 127.0.0.1:9090 --model ...
curl -s http://127.0.0.1:9090/metrics
```

In a compose file, set the variable on the server's service and publish
the port to wherever the scraper runs:

```yaml
    environment:
      TURBO_KSERVE_METRICS_LISTEN: 0.0.0.0:9090
    ports:
      - "127.0.0.1:9090:9090"
```

## The convention

The scrape follows three references, in this order.

1. **Prometheus naming.** Names are `snake_case` with the
   `turbo_kserve_` prefix (the standard `process_*` names keep theirs),
   in base units with the unit as a suffix (`_seconds`, `_bytes`), and a
   counter ends in `_total`
   ([naming practices](https://prometheus.io/docs/practices/naming/)).
2. **OpenTelemetry RPC semantic conventions** for the labels of the gRPC
   call series, in their Prometheus spelling: `rpc_system_name` is
   always `grpc`; `rpc_method` is the fully-qualified
   `package.Service/Method`, and `_OTHER` for a path the protos do not
   define, so a client cannot add series by sending junk paths;
   `rpc_status_code` is the gRPC status name (`OK`,
   `DEADLINE_EXCEEDED`, ...). There is no `rpc_service` label (the
   conventions fold it into `rpc_method`) and no `error_type` label
   (`rpc_status_code` says the same).
3. **A `model` label on inference series**, as KServe, Triton and Text
   Embeddings Inference key theirs. Its value is the served name, so the
   label set is bounded by the served-models limit, and a model's series
   leave the scrape when it is unloaded.

## Formats

The listener answers in the Prometheus text format (`text/plain;
version=0.0.4`) unless the scraper's `Accept` header prefers
`application/openmetrics-text`, which is answered in OpenMetrics 1.0
(`application/openmetrics-text; version=1.0.0`). Prometheus asks for
OpenMetrics by default. The series are the same in both. OpenMetrics
names a counter family without its `_total` and the build family
without its `_info` in the `# TYPE` line, writes whole histogram bounds
with a decimal point (`le="1.0"`), and ends with `# EOF`.

The lines of a request may end in CR LF or in a bare line feed, as a
hand-typed `printf 'GET /metrics HTTP/1.1\n\n' | nc` sends them. A
client that starts a request and does not end its head with a blank
line within 10 seconds is answered `408 Request Timeout`; one that
connects and sends nothing is closed without an answer.

## Families

| Family | Type | Labels | Meaning |
|---|---|---|---|
| `process_cpu_seconds_total` | counter | none | User and system CPU time the server has used. Unix only. |
| `process_resident_memory_bytes` | gauge | none | Resident memory of the server. Linux only. |
| `process_start_time_seconds` | gauge | none | When the server started, in seconds since the Unix epoch. |
| `turbo_kserve_build_info` | info | `version`, `commit` | Always 1. `version` is the crate version; `commit` is the source commit when the build set `TURBO_KSERVE_BUILD_COMMIT`, else `unknown`; release archives and images, and the published zoo image, set it to the commit they were built from (docs/release.md). A gauge in the text format. |
| `turbo_kserve_rpc_requests_total` | counter | `rpc_system_name`, `rpc_method`, `rpc_status_code` | Completed gRPC calls. |
| `turbo_kserve_rpc_duration_seconds` | histogram | `rpc_system_name`, `rpc_method`, `rpc_status_code` | Whole-call duration, from the request's arrival to the end of its response. For what a model's share of it was, read the `turbo_kserve_model_*` series. |
| `turbo_kserve_inflight_streams` | gauge | none | Active streaming RPCs (`AnalyzeStream` and `AnalyzeDocumentProgressive`). |
| `turbo_kserve_inflight_documents` | gauge | none | Documents currently executing across unary and streaming calls. |
| `turbo_kserve_queued_documents` | gauge | none | Stream documents admitted and awaiting completion. |
| `turbo_kserve_queued_bytes` | gauge | none | Stream document bytes admitted and awaiting completion. |
| `turbo_kserve_model_session_requests_total` | counter | `model`, `priority`, `outcome` | Asks for a session of the model. `priority` is the lane asked in: `interactive`, `bulk`, or `none` for a call that joins neither (a `ModelInfer` without `x-turbo-priority`). `outcome` is `granted`, `busy` (refused at once with `TURBO_E_BUSY`), or `cancelled` (the deadline passed or the caller went away while it waited). An `AnalyzeStream` batch counts when it is granted its session, in `bulk`; its retries while every session is held are not asks. With request batching ([grpc.md](grpc.md), Request batching) a batch asks once for all its calls, in its lane; a call the full batching queue refuses counts as `busy`, and a call dropped from that queue because its deadline passed or its caller went away counts as `cancelled`, each in its batch's lane. A `turbo:gliner` or `turbo:zero-shot-relations` step asks once for each encoder run, in its call's lane. A lane nothing has asked in has no series. |
| `turbo_kserve_model_queue_depth` | gauge | `model`, `priority` | Asks waiting for a session of the model right now, in the `interactive` and in the `bulk` lane; each lane is there at 0. A call that joins neither lane never waits, so it is in neither. Calls that wait to join a batch (request batching) are not asks yet and are not counted. |
| `turbo_kserve_model_queue_wait_seconds` | histogram | `model`, `priority` | How long a granted ask waited for its session. A call counts from when it asked. An initial `AnalyzeStream` batch counts once from its oldest document's admission, including the stream's batching and backlog. Each single-document retry counts from its own requeue, excluding the previous attempt. On a model with request batching ([grpc.md](grpc.md), Request batching) every batched call counts once, from its arrival to its batch's session, so the batching delay is in it. |
| `turbo_kserve_model_session_hold_seconds` | histogram | `model` | How long a session was held per grant: writing the inputs, every forward pass, and reading the results. This is the service time the queue in front of the model sees. For a GLiNER, GLiNER2 or GLiREL package a grant is one encoder run. |
| `turbo_kserve_model_device_seconds` | histogram | `model` | One forward pass on the model's device. A call that runs several batches observes each. Progressive pipeline steps run their passes inside the analysis library and are counted in the hold alone. |
| `turbo_kserve_model_run_failures_total` | counter | `model` | Forward passes that failed on the device. The short passes the server makes itself after a failed one ([kserve.md](kserve.md), A model that is down) are in no series of the model. |
| `turbo_kserve_batch_size` | histogram | `model` | Rows per forward pass. `model` is empty for the batches that run no model (`AnalyzeStream` document graphs). |
| `turbo_kserve_model_batch_requests` | histogram | `model` | `ModelInfer` calls joined in each batch the model's request batching formed ([grpc.md](grpc.md), Request batching). Only a model that has formed a batch has it, so a server with no `--batching` carries no series for it. |
| `turbo_kserve_device_queue_depth` | gauge | `device`, `backend`, `kind` | Documents queued or executing per runtime device. |
| `turbo_kserve_device_active_sessions` | gauge | `device`, `backend`, `kind` | Held sessions currently executing per runtime device. A GLiNER or GLiNER2 package with a core bundle counts each of its encoder sessions here or in the idle gauge; a package without one runs its encoder on the CPU with no session and counts in neither. |
| `turbo_kserve_device_idle_sessions` | gauge | `device`, `backend`, `kind` | Idle sessions available per runtime device. |
| `turbo_kserve_device_poisoned_package_sessions` | gauge | `device`, `backend`, `kind` | Loaded GLiNER and GLiNER2 core encoder sessions whose run mutex has been poisoned. They still count as either active or idle. Each of a package's `sessions` is counted, here and in the active and idle gauges. |
| `turbo_kserve_device_memory_total_bytes` | gauge | `device`, `backend`, `kind` | Memory of each device a model is loaded on: host memory for a CPU or a device that shares it. Absent where the backend reports none (Hailo). |
| `turbo_kserve_device_memory_used_bytes` | gauge | `device`, `backend`, `kind` | Memory of the device in use at the scrape, by every process on it, read from the driver each time. Absent where the backend does not report free memory (the Intel NPU, Hailo, a Metal device with its own memory). |
| `turbo_kserve_bundle_loads_total` | counter | `status` | Bundle load attempts (`ok` or `error`), a config reload's included ([grpc.md](grpc.md), Reloading the config file). A reload's load whose warming pass then fails counts `ok`; the reload is refused and the load dropped. |
| `turbo_kserve_bundle_unloads_total` | counter | none | Unloaded model bundles. Each model a config reload replaces or removes counts one when the swap lands. |
| `turbo_kserve_loaded_bundles` | gauge | none | Currently loaded model bundles, GLiNER and GLiNER2 packages included. |
| `turbo_kserve_cancelled_before_exec_total` | counter | none | Calls cancelled or expired (`grpc-timeout`) before touching a device session. An `AnalyzeStream` call counts once when it ends with documents no session was given, whatever ended it: its deadline, the client's cancel, input that fails, the client gone, or the server's own failure (a batch task that failed, a reader that was lost). |
| `turbo_kserve_documents_total` | counter | `method`, `outcome`, `turbo_code` | Documents answered inside an `AnalyzeStream` call: `outcome` is `ok` or `failed`, and `turbo_code` the failure's status name (`TURBO_OK` for a result). A stream whose every document failed is still one OK call in `turbo_kserve_rpc_requests_total`, so alert on this one. |
| `turbo_kserve_steps_total` | counter | `step`, `outcome`, `turbo_code` | `AnalyzeDocumentProgressive` steps: `ok`, `failed` with its status, or `skipped`: a step it depends on failed, carrying that failure's status, or the step stored skipped outputs on its own, with `TURBO_OK`. Each step is counted once per call. |
| `turbo_kserve_sink_offered_total` | counter | none | Completed documents offered to the sink queue. The `turbo_kserve_sink_*` series exist only with `--sink-endpoint` ([grpc-sink.md](grpc-sink.md)). |
| `turbo_kserve_sink_forwarded_total` | counter | none | Documents sent on a sink call that is open or acknowledged them as received. |
| `turbo_kserve_sink_accepted_total` | counter | none | Documents the sink's summaries counted accepted. |
| `turbo_kserve_sink_rejected_total` | counter | none | Documents the sink's summaries counted rejected. |
| `turbo_kserve_sink_dropped_total` | counter | none | Documents dropped because the sink queue was full. |
| `turbo_kserve_sink_refused_total` | counter | none | Document graphs refused before the sink queue. |
| `turbo_kserve_sink_unconfirmed_total` | counter | none | Documents sent on a sink call that ended without acknowledging them. |
| `turbo_kserve_sink_abandoned_total` | counter | none | Documents left in the sink queue when a stop ended the drain. |
| `turbo_kserve_sink_failed_calls_total` | counter | none | Sink calls that ended in an error. |
| `turbo_kserve_sink_queued_items` | gauge | none | Documents waiting in the sink queue. |
| `turbo_kserve_sink_queued_bytes` | gauge | none | Encoded bytes waiting in the sink queue. |

The duration histograms share one set of bounds, in seconds: 0.0005,
0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10.
`turbo_kserve_batch_size` and `turbo_kserve_model_batch_requests` count
in powers of two from 1 to 256.

The `turbo_kserve_model_*` series exist for the models whose sessions
stand behind a session queue. A bundle's model is one. A GLiNER, GLiNER2
or GLiREL package with a core encoder bundle is one too: its steps ask
for an encoder session in their call's lane ([gliner.md](gliner.md),
Sessions and limits in the server), so its asks, waits, waiting asks and
holds are counted as a bundle's are. Its encoder runs happen inside the
analysis library, so `turbo_kserve_model_device_seconds`,
`turbo_kserve_model_run_failures_total` and `turbo_kserve_batch_size`
count nothing for it. A package without a core bundle runs its encoder
on the CPU with no session: nothing waits, and it has none of these
series, under any `model` value. Its calls show in
`turbo_kserve_rpc_duration_seconds`, and the package itself in
`turbo_kserve_loaded_bundles`.

## Reading queue wait against device time

A slow call is slow for one of three reasons, and the model series tell
them apart:

- `turbo_kserve_model_queue_wait_seconds` rises when calls stand in
  front of a model whose sessions are all held: add sessions, or look
  at which lane is waiting. `turbo_kserve_model_queue_depth` is how many
  stand there now.
- `turbo_kserve_model_device_seconds` rises when the forward pass
  itself is slow: the device, the batch size
  (`turbo_kserve_batch_size`), or the sequence lengths.
- `turbo_kserve_model_session_hold_seconds` well above the device time
  of its passes is time spent tokenizing and copying while the session
  is held.

## Changed label names

Earlier builds labelled the gRPC call series `service`, `method` and
`code`, an unknown path read `service="unknown",method="unknown"`,
`turbo_kserve_rpc_duration_seconds` had no status label, and
`turbo_kserve_batch_size` had no labels. The metric names are the same;
a dashboard or alert that selects on the old labels needs the new ones:

| Before | Now |
|---|---|
| `service="inference.GRPCInferenceService",method="ModelInfer"` | `rpc_method="inference.GRPCInferenceService/ModelInfer"` |
| `code="OK"` | `rpc_status_code="OK"` |
| `service="unknown",method="unknown"` | `rpc_method="_OTHER"` |
| `turbo_kserve_batch_size_bucket{le="8"}` | `sum without (model) (turbo_kserve_batch_size_bucket{le="8"})` |
