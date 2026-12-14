# HTTP/JSON routes for outside callers

`turbo-kserve` is a gRPC server. For callers outside the system that
speak a third-party HTTP/JSON wire format and cannot be changed (RAG
frameworks, evaluation harnesses, editors, anything written against the
OpenAI embeddings API or the Cohere and Jina rerank API), and for
outside adopters who want chunking without a gRPC client, it can also
answer a small set of HTTP/JSON routes on a separate listener. The listener is off unless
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

- **gRPC first.** Each route is a thin adapter over a gRPC call the
  server already answers, one call per request. It computes nothing and adds no
  feature: what a route needs is first in the gRPC call's own answer. The
  vectors of `POST /v1/embeddings` are the bytes `ModelInfer` answers for
  the same rows, and `server/tests/json_edge/parity.rs` holds them to
  that bit for bit.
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
| `POST /v2/embed` | `inference.GRPCInferenceService/ModelInfer` ([kserve.md](kserve.md)), once: the plain call for one group of types, else naming an output per group |
| `GET /v1/models`, `GET /v1/models/{name}` | `turbo.result.v1.AnalysisService/Capabilities` ([grpc-analysis.md](grpc-analysis.md)) |
| `POST /v1/rerank` | `turbo.result.v1.AnalysisService/RerankAndHighlight` ([grpc-analysis.md](grpc-analysis.md), Rerank and highlight) |
| `POST /v1/chunks` | `turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive` ([grpc-analysis.md](grpc-analysis.md)) |

The light build ([kserve-lite.md](kserve-lite.md)) does not serve
`RerankAndHighlight` or `AnalyzeDocumentProgressive`, so its
`POST /v1/rerank` and `POST /v1/chunks` answer what those calls answer
there: `UNIMPLEMENTED`, a 501 whose message names the build.

### Unsupported OpenAI routes

Text generation, chat completions and media endpoints are out of scope
for `turbo-kserve` ([README.md](../README.md), Scope and non-goals;
[integration.md](integration.md)). Requests to `/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, `/v1/audio/*` and `/v1/images/*`
answer `501 Not Implemented` with an OpenAI error object
(`type: "server_error"`, `code: "UNIMPLEMENTED"`) stating that
generation is not served and pointing to the scope documentation.
Unknown paths still answer `404 Not Found`. Sending a generation-only
field (such as `temperature`, `max_tokens` or `stream`) to
`POST /v1/embeddings` is refused by name with `400 Bad Request`.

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
| `embedding_types` | Optional non-empty array of `"float"`, `"int8"`, `"uint8"`, `"binary"`, `"ubinary"`, `"base64"`. Defaults to `["float"]`. | The requested outputs: `vectors` (`float`, `base64`), `vectors_int8` with `[-1.0, 1.0]` `int8_ranges` (`int8`, and `uint8` as `byte ^ 0x80`), `vectors_ubinary` (`ubinary`, and `binary` as `ubinary - 128`, i.e. `(byte ^ 0x80) as i8`, matching `uint8` and sentence-transformers `quantize_embeddings`). One group alone names none: it is the plain call, with `quantization` `QUANTIZE_INT8` or `QUANTIZE_UBINARY` for a code group, as a gRPC caller sends it. |
| `truncate` | Optional: `"NONE"`, `"START"`, or `"END"`; absent or null is `"END"`, Cohere's default. | `truncate`: `TRUNCATE_NONE`, `TRUNCATE_LEFT`, or `TRUNCATE_RIGHT`. The route always sends it, so a request that leaves it out is cut at the end as Cohere cuts it, whatever the bundle's own `tokenizer.truncation` says. |
| `output_dimension` | Optional integer Matryoshka width declared by the model. | `output_dim` |

Any other field is refused by name with a 400. The route makes one
`ModelInfer`, so every type comes from one encoder run under the
client's `grpc-timeout`. A request whose types fall in one group
(`float`/`base64`, `int8`/`uint8`, `ubinary`/`binary`) makes the plain
call for that group, which joins a batch as the same gRPC call does
(grpc.md, Request batching). Types in two or more groups make one call
naming one output per group (kserve.md, Several outputs from one run),
which runs alone. The answer carries `id`,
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

The `int8` and `uint8` codes use the fixed `[-1.0, 1.0]` range in every
dimension, not ranges calibrated on the model's vectors as Cohere's
are. For a normalized vector most values lie near 0, so most codes land
in a few buckets around 0 (the example's `[1, -6]`): the codes are there
for wire compatibility, not for retrieval quality. For quantized
retrieval, use `ubinary`, or ModelInfer's `vectors_int8` with ranges
measured on your own corpus.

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

## POST /v1/rerank

The request is a Cohere v2 rerank request, which is also Jina's. It must
be sent as `Content-Type: application/json`.

```sh
curl -s http://127.0.0.1:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model": "bge-reranker-base", "query": "reset a password",
       "documents": ["Open Settings to reset it.", "Tomatoes need sun."],
       "top_n": 1, "relevant_spans": {"mode": "enabled"}}'
```

| Field | Meaning | In the `RerankAndHighlight` request |
|---|---|---|
| `model` | Required. The served rerank model's name, as `GET /v1/models` lists it. | `rerank_model` |
| `query` | Required. The query every document is scored against. | `query` |
| `documents` | Required. An array of strings, or of objects with a `text` string. The two may be mixed. | `candidates`, one per document, each its `text` |
| `top_n` | The most results answered, best first. Left out or 0, every document is answered. | `top_n` |
| `return_documents` | `true` answers each result with its `document`. `false` is the default, as in Cohere's API; a Jina client that wants the text back sets it. | Not sent: the text is the request's own. |
| `relevant_spans` | An object. `mode` (required) is `"enabled"` or `"disabled"`. Enabled, each result is answered with the spans of its text that carry the match. `max_spans` is the most spans per result (2 when left out). `threshold`, when set, leaves out a span scoring under it; left out, every span the call attributes is answered. | `highlight_mode` `AUTO` (else `NONE`), `highlight_top_k` the number of documents, `max_snippets_per_candidate`, `highlight_min_score`, and `offsets` `OFFSET_MODE_CODE_POINT` |

Any other field is refused by name with a 400. That includes Cohere's
`max_tokens_per_doc` and `priority` and Jina's `max_chunks_per_doc` and
`rank_fields` with a value: the call has no option they would set, and
a document longer than the model's window is scored as the call scores
it. `null` for one of them, or for an optional field, is the field left
out. Use the `x-turbo-priority` header for the lane a request waits in.
With that header absent, when the call waits for a session at all (an
empty `documents` list answers without one), it queues as `interactive`
until a session frees, its `grpc-timeout` passes, or the full queue
refuses it with a 429.

```json
{
  "model": "bge-reranker-base",
  "results": [
    {
      "index": 0,
      "relevance_score": 0.9731,
      "relevant_spans": [{"start": 0, "end": 26, "score": 0.81}]
    }
  ],
  "meta": {"tokens": {"input_tokens": 26}},
  "usage": {"total_tokens": 26}
}
```

`results` is the call's `results` in the call's order: best first by
calibrated probability, then by raw score, then by input order. `index`
is the document's place in the request (`input_index`).
`relevance_score` is the call's `calibrated_probability`, a number from
0 to 1: the model's score through the calibration its bundle ships
(`calibration.tcal`), or through the plain logistic function when the
bundle ships none. Each number is the shortest decimal that reads back
as the same float64. `document` is `{"text": ...}`, present only with
`return_documents`. `relevant_spans` is present only when the request
enabled it, and may be empty; each entry is one of the call's
`highlights`: `start` and `end` are offsets into the document's text in
Unicode code points (`end` exclusive), and `score` is the highlight's
score on the highlight mode's own scale, which is not the scale of
`relevance_score`. `meta.tokens.input_tokens` (Cohere's spelling) and
`usage.total_tokens` (Jina's) are both the call's `rerank_input_tokens`:
the tokens every document gave the rerank model, each window of a
document longer than the model's window counted with its query and
special tokens, summed over every document scored, also those `top_n`
leaves out. The spans' highlight pass is not counted
([grpc-analysis.md](grpc-analysis.md), Rerank and highlight). The answer
has no `id` and no billed units: the call answers neither.

A calibration sent with the request, an embedding or extractive QA
model for the highlights, sentence spans given by the caller, offsets
in UTF-8 or UTF-16 and the conformal p-value are on the gRPC call.

## POST /v1/chunks

This route is turboembed's own, for an outside adopter who wants a text
cut into chunks sized for a model, with each chunk's vector, in one
request. It must be sent as `Content-Type: application/json`.

```sh
curl -s http://127.0.0.1:8080/v1/chunks \
  -H 'Content-Type: application/json' \
  -d '{"model": "all-minilm-l6-v2", "max_tokens": 128,
       "text": "# Notes\n\nA first paragraph. A second sentence.\n\n## More\n\nAnother paragraph."}'
```

| Field | Meaning | In the `AnalyzeDocumentProgressive` request |
|---|---|---|
| `model` | Required. Name a served embedding model. An empty or whitespace-only name returns HTTP 400. The model's tokenizer counts the budget, and the model embeds the chunks. | `model` |
| `text` | Required. The document, as plain text or Markdown. | `text` |
| `max_tokens` | The most tokens of the model's one chunk may hold. Left out or 0, the model's window. | `chunk_budget.max_tokens` |
| `target_tokens` | The size the chunker aims for. Left out or 0, half of `max_tokens`. | `chunk_budget.target_tokens` |
| `offsets` | The unit of `start` and `end`: `"utf8"` (bytes, the default), `"utf16"` (code units) or `"code_point"`. | `offsets`, and `typed_result.offsets` |
| `return_embeddings` | `false` leaves the vectors out and does not compute them. `true` is the default. | Whether `steps` ends in `turbo:chunk-vectors` |
| `return_text` | `true` answers each row's `text`. `false` is the default. | `typed_result.chunk_text` |

The call runs the steps `turbo-structure:blocks`,
`turbo-sentdetect:rules`, `turbo-tokenize:uax29-untyped`,
`turbo:structure-boundaries`, `turbo:subwords`, `turbo:chunker` and,
unless `return_embeddings` is `false`, `turbo:chunk-vectors`, and asks
for the typed projection of the source view (`typed_result`). Any other
field is refused by name with a 400, and `null` for an optional field
is the field left out.

```json
{
  "object": "list",
  "model": "all-minilm-l6-v2",
  "offsets": "utf8",
  "data": [
    {"object": "chunk", "index": 0, "start": 0, "end": 78, "level": 1, "parent": null,
     "tokens": 21, "over_budget": false, "embedding": [0.0123, -0.0456]},
    {"object": "chunk", "index": 1, "start": 0, "end": 49, "level": 0, "parent": 0,
     "tokens": 13, "over_budget": false, "embedding": [0.0789, 0.0012]}
  ]
}
```

`data` is the `turbo:chunks` layer of the call's typed projection, row
for row in the layer's order. `start` and `end` are the row's span of
`text` in the request's `offsets` (`end` exclusive): the text of a
chunk is that slice of the text sent. With `return_text` `true`, each
row also has `text`, written before `embedding`: the call's
`ChunkAnnotation.text`, that same slice as a JSON string, so a caller
need not slice by UTF-8 bytes or UTF-16 units itself. Left out or
`false`, the row has no `text` key and the answer is as it was before
the field existed. `level` 0 is a chunk to index. In a text with headings, each
top-level section is also answered as a `level` 1 row placed before the
chunks cut from it; those chunks name it in `parent` (its `index`), and
a row with no section above it has `parent` `null`. `tokens` is the
row's count of the model's tokens (`model_tokens`), and `over_budget`
is `true` for a row that holds more than `max_tokens`: a section row
may, and a chunk does only when one unit the chunker never cuts, such
as a single sentence, is over the budget alone. `embedding` is the
row's entry in the `turbo:embeddings<turbo:chunks>` layer: the vector
pooled over the row's tokens from one encoder pass over each window of
the text (late pooling), not from a pass per chunk, as float32 numbers
in their shortest exact decimal, or `null` for a row with no token of
the model's. With `return_embeddings` `false` the key is
absent. An empty `text` answers an empty `data`.

A `max_tokens` over the model's window, one that leaves no room for
text beside the model's special tokens, and a `target_tokens` over
`max_tokens` are the call's `TURBO_E_INVALID_ARGUMENT`, a 400. A step
that fails ends the request with that step's failure (the first
`step_failed` event of the call) under its own status, and no chunks.

Named profiles, the other layers of the projection (sentences, tokens,
structure, entities), a structure seed from a parser, PII output and
the events of the stream as they happen are on the gRPC call.

## Headers

| Header | Meaning |
|---|---|
| `Authorization: Bearer TOKEN` | Required when the server has bearer tokens (`--bearer-token`, `--admin-bearer-token`): the tokens that open the route's gRPC call open the route. A missing or wrong token is a 401 on every API path of the listener. `GET /livez` and `GET /readyz` (and `GET /readyz?model=NAME`) are exempt and answer plain text with no model data. |
| `traceparent` | Optional W3C trace context forwarded to `ModelInfer` when OTLP trace export is enabled ([grpc.md](grpc.md)). |
| `x-turbo-priority: interactive` or `bulk` | The priority lane the request waits in for a session, as on gRPC ([grpc.md](grpc.md)). With the header absent, `POST /v1/embeddings` does not wait: a model with every session busy answers 429 at once (on a model with request batching it waits with the `bulk` calls instead). `POST /v1/rerank` and `POST /v1/chunks`, when they wait for a session, queue as `interactive`, as `RerankAndHighlight` and `AnalyzeDocumentProgressive` do; a rerank with no documents and chunks with `return_embeddings: false` take no session and do not wait. |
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
(`--max-message-bytes`, 64 MiB by default), and so may the gRPC
message it becomes. The answer may be as large as a gRPC reply; for
`POST /v1/chunks` that limit holds each event of the call's stream.

Cross-origin browser calls are not served: there is no CORS answer, and
a body that is not sent as `application/json` is refused with a 415
before it is read.

Connection and read timers bound slow or idle clients:

- **TLS handshake:** 10 seconds, run off the accept loop; a stalled
  handshake closes only its own connection.
- **Request head and idle keep-alive:** 10 seconds to send a complete
  HTTP/1.1 request line and headers on a new connection or between
  keep-alive requests, or the listener closes the connection.
- **Request body:** 30 seconds without a byte arriving (`408`).

Open connections are not capped separately by the listener beyond the
process file-descriptor limit, matching the gRPC listener; put a reverse
proxy in front when exposing the listener beyond loopback or a trusted
network.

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
| 400 | `invalid_request_error` | The body is not the JSON the route takes; `INVALID_ARGUMENT`; `TURBO_E_CAPACITY` (too many rows, or a row too long); `TURBO_E_UNSUPPORTED_OPTION` (a `dimensions` the model does not declare, or a model whose task is not the route's, such as an embedding model sent to `POST /v1/rerank`), which gRPC answers `UNIMPLEMENTED`; an answer over the reply limit |
| 401 | `authentication_error` | `UNAUTHENTICATED`: no bearer token, or a wrong one. Sent with `WWW-Authenticate: Bearer`. |
| 403 | `permission_error` | `PERMISSION_DENIED` |
| 404 | `invalid_request_error` | No such route; `NOT_FOUND`: no served model of that name |
| 405 | `invalid_request_error` | A route's path with another method. Sent with `Allow`. |
| 408 | `invalid_request_error` | The request body stopped arriving for 30 seconds |
| 413 | `invalid_request_error` | `RESOURCE_EXHAUSTED`: the body, or the message it becomes, is over `--max-message-bytes` |
| 415 | `invalid_request_error` | The body was not sent as `application/json` |
| 429 | `rate_limit_error` | `TURBO_E_BUSY`: every session is held, or the model's queue is full. Sent with `Retry-After: 1`. gRPC answers it `UNAVAILABLE`. |
| 500 | `server_error` | `INTERNAL`, `UNKNOWN`, `DATA_LOSS` |
| 501 | `server_error` | `UNIMPLEMENTED`: unsupported OpenAI generation or media routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/audio/*`, `/v1/images/*`) |
| 503 | `server_error` | `FAILED_PRECONDITION` and `UNAVAILABLE`: the model is not loaded yet, a device is away, or the server is still starting |
| 504 | `server_error` | `DEADLINE_EXCEEDED`: the request's `grpc-timeout` passed |

## Metrics

A request to a route is counted in `turbo_kserve_rpc_requests_total`
and its latency histogram as the gRPC call the route makes, under the
gRPC status code its answer stands for ([metrics.md](metrics.md)): a
`POST /v1/embeddings` or `POST /v2/embed` request is one
`inference.GRPCInferenceService/ModelInfer` call (one forward pass in the
per-model series, whatever `embedding_types` asks for), a rerank request
is one `turbo.result.v1.AnalysisService/RerankAndHighlight` call and a
chunks request is one
`turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive` call.

A request that makes no gRPC call is counted under the fixed
`rpc_method="_OTHER"` label: `NOT_FOUND` for an unknown path,
`UNIMPLEMENTED` for a known path with the wrong method and for the
refused OpenAI generation and media routes (the 501s), and
`UNAUTHENTICATED` when such a request has no token or a wrong one.
Invented paths do not grow series cardinality. A missing or wrong token on a
route that does match is counted as that route's gRPC call, as over gRPC.
