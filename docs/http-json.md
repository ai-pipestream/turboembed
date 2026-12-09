# HTTP/JSON routes for outside callers

`turbo-kserve` is a gRPC server. For callers outside the system that
speak a third-party HTTP/JSON wire format and cannot be changed (RAG
frameworks, evaluation harnesses, editors, anything written against the
OpenAI embeddings API), it can also answer a small set of HTTP/JSON
routes on a separate listener. The listener is off unless
`--http-listen ADDR:PORT` (`TURBO_KSERVE_HTTP_LISTEN`) is given.

```sh
turbo-kserve --listen 0.0.0.0:8001 --http-listen 127.0.0.1:8080 --model ...
curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model": "all-minilm-l6-v2", "input": ["first text", "second text"]}'
```

An OpenAI client needs only its base URL changed to
`http://127.0.0.1:8080/v1`, and its API key set to one of the server's
bearer tokens when the server has any.

## The rules

These routes are an edge, not a second API ([AGENTS.md](../AGENTS.md)).

- **gRPC first.** Each route is a thin adapter over one gRPC call the
  server already answers. It computes nothing and adds no feature: what
  a route needs is first in the gRPC call's own answer. The vectors of
  `POST /v1/embeddings` are the bytes `ModelInfer` answers for the same
  rows, and `server/tests/json_edge/parity.rs` holds them to that bit
  for bit.
- **Outside callers only.** Services inside the system call the gRPC
  API. Nothing in this repository calls a route:
  `bench/tests/tree/json_edge.rs` fails the build when a crate, client,
  script, page or workflow names one.
- **No JSON form of a proto message.** Requests are read and answers
  written by hand, field by field, in the third party's own spelling.
  The server links no JSON crate, the generated proto types have no
  serde derives, and no transcoding gateway is used.
- **Held to the call's own limits.** A request passes the checks its
  gRPC call passes: the same bearer tokens, TLS and client certificates,
  message limits, priority lanes and deadlines.

| Route | gRPC call it makes |
|---|---|
| `POST /v1/embeddings` | `inference.GRPCInferenceService/ModelInfer` ([kserve.md](kserve.md)) |
| `POST /v2/embed` | `inference.GRPCInferenceService/ModelInfer` ([kserve.md](kserve.md)) |
| `GET /v1/models`, `GET /v1/models/{name}` | `turbo.result.v1.AnalysisService/Capabilities` ([grpc-analysis.md](grpc-analysis.md)) |

## POST /v1/embeddings

The request is an OpenAI embeddings request. It must be sent as
`Content-Type: application/json`.

| Field | Meaning | In the `ModelInfer` request |
|---|---|---|
| `model` | Required. The served model's name, as `GET /v1/models` lists it. | `model_name` |
| `input` | Required. A string, an array of strings, an array of token ids, or an array of arrays of token ids. | `texts`; or `ids` and `mask`, each row padded on the right to the longest under a mask that keeps its own tokens |
| `encoding_format` | `"float"` (the default): each vector an array of numbers. `"base64"`: each vector its little-endian float32 bytes in base64, which is exact and about a third of the size. | Not sent: it is only how the answer's bytes are written. |
| `dimensions` | A vector width the model declares (its Matryoshka widths): the vector is cut to that prefix and renormalized. | the `output_dim` parameter |
| `user` | Accepted and not read. | Not sent. |

Any other field is refused by name with a 400, so an option the server
would not honour is never dropped in silence. A field given twice, a
token id outside an int32, an empty `input` and an `input` that mixes
its forms are refused the same way. `null` for an optional field is the
field left out.

The answer is the OpenAI embeddings answer:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456]},
    {"object": "embedding", "index": 1, "embedding": [0.0789, 0.0012]}
  ],
  "model": "all-minilm-l6-v2",
  "usage": {"prompt_tokens": 9, "total_tokens": 9}
}
```

`data` holds one entry per input, in the input's order. Each number is
the shortest decimal that reads back as the same float32. `model` is
the served name. `usage.prompt_tokens` and `usage.total_tokens` are the
call's `input_tokens` response parameter: the tokens the rows gave the
model, counted by the tokenizer pass that ran, with special tokens and
any prompt prefix included.

What `ModelInfer` does with a request that names no other parameter,
this route does: a text longer than the model's token budget is cut as
that call cuts it, and a model with request batching (`--batching`)
gathers these requests with its gRPC ones.

The route serves float32 answers. Quantized vectors, prompt roles,
pooling and the other `ModelInfer` parameters are on the gRPC call.

## POST /v2/embed

The request is a Cohere v2 embed request (`Content-Type: application/json`).

| Field | Meaning | In the `ModelInfer` request |
|---|---|---|
| `model` | Required. The served model's name, as `GET /v1/models` lists it. | `model_name` |
| `texts` | Required. Non-empty array of strings. | `texts` |
| `input_type` | Optional: `"search_document"`, `"search_query"`, `"classification"`, or `"clustering"`. | `prompt_role` (`PROMPT_DOCUMENT`, `PROMPT_QUERY`, or `PROMPT_NONE`). Never invents a prefix; if the bundle declares no matching prefix, the field is ignored and `meta.warnings` says so. |
| `embedding_types` | Optional non-empty array of `"float"`, `"int8"`, `"uint8"`, `"binary"`, `"ubinary"`, `"base64"`. Defaults to `["float"]`. | `quantization`: `QUANTIZE_NONE` (`float`, `base64`), `QUANTIZE_INT8` with unit-sphere `[-1.0, 1.0]` `int8_ranges` (`int8`, and `uint8` as `byte ^ 0x80`), `QUANTIZE_UBINARY` (`ubinary`, and `binary` as signed `i8`). |
| `truncate` | Optional: `"NONE"`, `"START"`, or `"END"`. | `truncate`: `TRUNCATE_NONE`, `TRUNCATE_LEFT`, or `TRUNCATE_RIGHT` (absent uses `TRUNCATE_MODEL`). |
| `output_dimension` | Optional integer Matryoshka width declared by the model. | `output_dim` |

Any other field is refused by name with a 400. The answer carries `id`,
`embeddings` keyed by each requested type, `texts`, and `meta`
(`api_version`, `billed_units.input_tokens`, `truncated_rows`, and `warnings`
when `input_type` was ignored):

```json
{
  "id": "embed-1",
  "embeddings": {
    "float": [[0.0123, -0.0456]],
    "int8": [[1, -6]]
  },
  "texts": ["first text"],
  "meta": {
    "api_version": {"version": "2"},
    "billed_units": {"input_tokens": 4},
    "truncated_rows": 0
  }
}
```

## GET /v1/models

Lists the loaded embedding and rerank models, by the names requests use,
in the order the server serves them:

```json
{
  "object": "list",
  "data": [
    {"id": "all-minilm-l6-v2", "object": "model", "created": 0, "owned_by": "turboembed", "task": "TASK_EMBED"}
  ]
}
```

`id` and `task` are the `name` and `task` of the model's entry in the
`Capabilities` answer. `created` is always 0 and `owned_by` always
`turboembed`, so the same server state always lists alike. A model that
is still loading is not listed. `GET /v1/models/{name}` answers the one
model object, or a 404 for a name the list does not have. A name with a
`/` in it may be written as it is or with `%2F`.

## Headers

| Header | Meaning |
|---|---|
| `Authorization: Bearer TOKEN` | Required when the server has bearer tokens (`--bearer-token`, `--admin-bearer-token`): the tokens that open the route's gRPC call open the route. A missing or wrong token is a 401 on every path of the listener. |
| `x-turbo-priority: interactive` or `bulk` | The priority lane the request waits in for a session, as on gRPC ([grpc.md](grpc.md)). Without it a request does not wait: a model with every session busy answers 429 at once. |
| `grpc-timeout` | The request's deadline, in gRPC's own spelling (`500m` is 500 milliseconds, `2S` two seconds). A request still waiting or running when it passes is cut and answered 504. |

## Transport

The listener speaks HTTP/1.1. When the server is given `--tls-cert` and
`--tls-key` it serves TLS with the same certificate, and with
`--tls-client-ca` it refuses a client that presents no certificate
signed by that CA, exactly as the gRPC listener does. Without them it
is plaintext: bind it to loopback or put it behind a proxy that
terminates TLS, since a bearer token sent in plaintext can be read on
the way.

A request body may be as large as one gRPC message
(`--max-message-bytes`, 64 MiB by default), and so may the `ModelInfer`
message it becomes. The answer may be as large as a gRPC reply.

Cross-origin browser calls are not served: there is no CORS answer, and
a body that is not sent as `application/json` is refused with a 415
before it is read.

## Errors

A refusal is the OpenAI error object, with the status of the gRPC call
the route made:

```json
{"error": {"message": "TURBO_E_BUSY: ...", "type": "rate_limit_error", "param": null, "code": "TURBO_E_BUSY"}}
```

`message` is the gRPC status message. `code` is the turbo status name
when the call gave one ([kserve.md](kserve.md), Errors), else the gRPC
code's name. OpenAI clients retry a 429 and a 5xx, so what a retry
cannot mend is a 4xx.

| HTTP | `type` | When |
|---|---|---|
| 400 | `invalid_request_error` | The body is not the JSON the route takes; `INVALID_ARGUMENT`; `TURBO_E_CAPACITY` (too many rows, or a row too long); `TURBO_E_UNSUPPORTED_OPTION` (a `dimensions` the model does not declare), which gRPC answers `UNIMPLEMENTED`; an answer over the reply limit |
| 401 | `authentication_error` | `UNAUTHENTICATED`: no bearer token, or a wrong one. Sent with `WWW-Authenticate: Bearer`. |
| 403 | `permission_error` | `PERMISSION_DENIED` |
| 404 | `invalid_request_error` | No such route; `NOT_FOUND`: no served model of that name |
| 405 | `invalid_request_error` | A route's path with another method. Sent with `Allow`. |
| 408 | `invalid_request_error` | The request body stopped arriving for 30 seconds |
| 413 | `invalid_request_error` | `RESOURCE_EXHAUSTED`: the body, or the message it becomes, is over `--max-message-bytes` |
| 415 | `invalid_request_error` | The body was not sent as `application/json` |
| 429 | `rate_limit_error` | `TURBO_E_BUSY`: every session is held, or the model's queue is full. Sent with `Retry-After: 1`. gRPC answers it `UNAVAILABLE`. |
| 500 | `server_error` | `INTERNAL`, `UNKNOWN`, `DATA_LOSS` |
| 503 | `server_error` | `FAILED_PRECONDITION` and `UNAVAILABLE`: the model is not loaded yet, or a device is away |
| 504 | `server_error` | `DEADLINE_EXCEEDED`: the request's `grpc-timeout` passed |

## Metrics

A request to a route is counted in `turbo_kserve_rpc_requests_total`
and its latency histogram as the gRPC call the route makes, under the
gRPC status code its answer stands for ([metrics.md](metrics.md)): a
JSON embeddings request is one `inference.GRPCInferenceService/ModelInfer`
call. The per-model series count it as they count any `ModelInfer`.
