# Python clients

Two wheels, both built from this directory by `build_wheel.py`,
attached to every release and uploaded to PyPI (docs/release.md):

- `turboembed`: the client library. Typed calls for embeddings,
  reranking and document analysis over the `turbo-kserve` gRPC API, with
  bearer tokens, TLS and mutual TLS, priority lanes and deadlines.
- `turboembed-proto`: the generated Protobuf and gRPC stubs for every
  service (`turbo.*.v1`, the Open Inference Protocol and gRPC health).
  The library requires the stub wheel of its own version.

Both need Python 3.10 or newer, `grpcio>=1.85.0` and
`protobuf>=7.35.1,<8`. Neither loads `libturbo` or runs a model in the
Python process: the server does the work, and Python talks to it over
gRPC.

## Install

Install the version of the server you call from PyPI; it brings the
stub wheel of the same version with it:

```sh
pip install turboembed==<version>
```

Or take both wheels from the release's assets and install them
together:

```sh
pip install turboembed-<version>-py3-none-any.whl turboembed_proto-<version>-py3-none-any.whl
```

Or build them from a checkout, in a virtual environment with
`grpcio-tools==1.85.0` and `protobuf==7.36.2`:

```sh
python clients/python/build_wheel.py --proto-dir server/proto --out-dir dist
python clients/python/build_wheel.py --proto-dir server/proto --out-dir dist --client
```

## The client library

```python
from turboembed import Client

passages = [
    "Water the tomatoes daily in spring.",
    "To reset a password, open Settings and choose Security.",
]

with Client("localhost:8081") as client:
    vectors = client.embed("all-minilm-l6-v2", passages, role="document")
    print(len(vectors), vectors.dim, vectors[0][:4])

    ranked = client.rerank("how do I reset my password", passages, model="bge-reranker-base")
    best = ranked[0]
    print(best.index, best.probability, best.text)

    doc = client.analyze("Grüße aus Zürich. 東京の会議は午後です。", profile="default-v1", model="all-minilm-l6-v2")
    for sentence in doc.sentences():
        print(sentence.start, sentence.end, sentence.text)
```

### Connecting

`Client(target, ...)` opens one channel. `target` is `host:port`
(plaintext), `http://host:port` or `https://host:port`.

| Argument | Meaning |
|---|---|
| `token` | Sent as `authorization: Bearer <token>` on every call. The client refuses to send it in plaintext to anything but a loopback address, as the Rust client does. |
| `tls` | `Tls(root_certificates=..., certificate_chain=..., private_key=..., server_name=...)`, PEM bytes. Turns on TLS for a bare `host:port`; the system roots verify the server when `root_certificates` is not given; a client certificate and key make it mutual TLS; `server_name` checks the server's certificate for that name. |
| `priority` | `interactive` (the default) or `bulk`: the device lane every call asks for (`x-turbo-priority`). `embed` takes its own for one call. |
| `timeout` | The deadline in seconds of every call that sets none. Each method also takes `timeout=`. A per-call `0` is refused, because gRPC does not expire it, and so is an infinite or NaN one, which gRPC ends at once; a negative per-call timeout is already spent and ends with `DEADLINE_EXCEEDED`. |
| `max_message_bytes` | The largest message sent or received, 64 MiB by default, the server's default request cap. |

The token, lane and deadline are on the channel, so the raw stubs carry
them too: `client.analysis` (`AnalysisService`), `client.inference`
(the Open Inference Protocol), and `client.stub(SomeServiceStub)` for any
other generated stub, such as the vocabulary or search services.

### Embeddings

`client.embed(model, texts, ...)` calls `ModelInfer` and answers an
`Embeddings`: one vector a text, in the texts' order, including an empty
string, which is one text. The output must be the one `FP32` tensor
named `vectors`, shaped `[batch, dim]` with `dim > 0`. A tensor named
`scores`, including class logits of width 2, or any other shape is
refused with `TurboError`. Each row is a list of floats; `raw` is the bytes
the server sent (little-endian float32,
row-major), for `numpy.frombuffer(e.raw, "<f4").reshape(-1, e.dim)`
without a copy. `input_tokens` and `truncated_rows` are the server's
counts for the whole call.

`role` (`query`, `document`, `none`) prepends the bundle's prefix; `dim`
keeps the first values of each vector, one of the widths the model
declares; `normalize` (`model`, `none`, `l2`), `truncate` (`model`,
`none`, `right`, `left`) and `max_tokens` are the request's own
(docs/kserve.md, Parameters). More texts than the model's `max_batch`
go as several calls, in order, of at most `batch_size` texts (the
model's `max_batch`, read once from `ModelMetadata`, when not given).
When the server refuses a batch as over its capacity (`TURBO_E_CAPACITY`)
the client reads `max_batch` again, and retries once if a reload made it
smaller. A model that declares no `max_batch` is refused until the call
names a `batch_size`. No texts answer no rows and `dim` 0, with no call.

### Reranking

`client.rerank(query, passages, model=..., ...)` calls
`RerankAndHighlight` and answers the passages best first, each a
`Reranked`: its `index` among the passages given, `doc_id`, `text`,
the cross-encoder's `logit` and the calibrated `probability`.
`highlights=True` (or `"subword_maxsim"`, `"range_pool"` with
`embed_model`, `"extractive_qa"` with `qa_model`) adds the spans of the
`top_k` best passages (10 when not given) that answer the query, at
most `max_snippets` each (2 when not given); their offsets are code
points of the passage, so `passage[h.start:h.end] == h.text`. The
answer holds every passage exactly once with its `doc_id`, and every
highlight is a non-empty span of its passage; an answer that breaks
either is refused with `TurboError` rather than passed on.

### Document analysis

`client.analyze(text, profile=..., steps=..., model=...)` runs one
document through `AnalyzeDocumentProgressive` and answers a `Document`:
its typed layers, the DocumentGraph bytes (`graph`, for
`InspectDocumentGraph` and the calls that take one) and the processing
`receipt`. Every span is in code points of `text`, the unit a Python
`str` indexes, so `doc.text[span.start:span.end] == span.text`.
`spans(layer, kind)`, `sentences()`, `tokens()` and `entities()` list
them; `proto` is the whole `TypedDocumentResult`. A span's `exact` is
false when one of its fragments was widened or deleted on the way to
code points (`SpanFragment.outcome`); a span outside the text, or one
without an outcome, is refused with `TurboError`. Where a release policy
withheld the text, `text` and each span's `text` are empty. A step that
fails raises `StepFailed`: `failures` lists every failed step, and
`document` is what the other steps finished (`None` when the stream
ended without it).

### Errors

A refused call raises `TurboError`: `code` is the gRPC status,
`turbo_code` and `field` the server's `turbo-code` and `turbo-field`
trailers (`TURBO_E_*` in decimal and the request field number it names,
docs/kserve.md, Errors; `None` where the server named none), and the
`grpc.RpcError` is its `__cause__`. An answer the client cannot read as
the result it promises also raises `TurboError`, with no `code`.
Arguments the client can check itself (a role, a lane, a token over
plaintext) raise `ValueError` or `TypeError` before anything is sent,
as does any call on a closed client. Whole-number arguments (`dim`,
`max_tokens`, `batch_size`, `top_k`, `max_snippets`, `query_tokens`)
are 1 or more: leave one out for the server's default rather than pass 0.

## The generated stubs

```python
import grpc
from turboembed_proto import turbo_analysis_pb2, turbo_analysis_pb2_grpc

with grpc.insecure_channel("localhost:8081") as channel:
    stub = turbo_analysis_pb2_grpc.AnalysisServiceStub(channel)
    caps = stub.Capabilities(turbo_analysis_pb2.CapabilitiesRequest())
```

## Tests

`scripts/package-proto-stubs.sh`, which the `proto` CI lane and the
release workflow run, installs both wheels on Python 3.10 with every
dependency at its lowest allowed version, runs the stub smoke tests here
against a server, and then runs `server/tests/python_client.rs`. That
test starts its own servers (a bearer token, an embedding and a rerank
model, and one over mutual TLS) and runs `client_test.py` with the
installed wheels, isolated from this directory, holding each answer of
the library to the generated stubs' own call on the same server.
