# gRPC document analysis quick start

Start at the root of the checkout containing this guide. Follow the [README quick start](../README.md#quick-start) to build the CPU server and the `potion-base-8M` bundle. Put this checkout's `target/release` directory and `grpcurl` on your PATH. For the Python example, use Python 3.10 or newer with pip.

## 1. Start `turbo-kserve`

If the README server is already running, continue in a second shell. Otherwise start it from the checkout root:

```sh
turbo-kserve --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2
```

In a second shell at the checkout root, select the proto files that match the server:

```sh
proto="$PWD/server/proto"
```

If a release supplies a server, a matching proto tarball and a Python wheel, you can use those assets together. The published v0.1.0 release lacks the proto tarball and wheel. For a release that includes them, run the following assignment **instead**, from inside the extracted proto archive's top-level directory:

```sh
proto="$PWD/proto"
```

## 2. `AnalyzeDocumentProgressive` with `grpcurl`

First run the `minimal-v1` profile (`minimal-v1` requires no model, so `model` is omitted) to extract document structure, sentences, and tokens:

```sh
grpcurl -plaintext -import-path "$proto" -proto turbo_analysis.proto \
    -d '{"doc_id": "d1",
         "text": "Grid storage grew quickly in Zurich. Batteries got cheaper for transit teams.",
         "profile": "minimal-v1"}' \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

Next run `default-v1` with `model` set to `"potion-base-8M"` and `typed_result` enabled (`OffsetMode.OFFSET_MODE_CODE_POINT`) so the `complete` event carries `TypedDocumentResult` directly with sentences, tokens, entities, chunks, and chunk vectors:

```sh
grpcurl -plaintext -import-path "$proto" -proto turbo_analysis.proto \
    -d '{"doc_id": "d2",
         "text": "Grid storage grew quickly in Zurich. Batteries got cheaper for transit teams.",
         "profile": "default-v1",
         "model": "potion-base-8M",
         "offsets": "OFFSET_MODE_CODE_POINT",
         "typed_result": {"offsets": "OFFSET_MODE_CODE_POINT"}}' \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

Each `AnalyzeProgressiveEvent` on the server stream holds one of:

- `AnalyzeProgressiveEvent.started`: arrives first once the DAG is built, listing planned `step_ids` and document views.
- `AnalyzeProgressiveEvent.layers_ready`: emitted as each stage completes with `completed_step`, stage number, and `duration_us`.
- `AnalyzeProgressiveEvent.step_failed`: reports the failed step and any dependent steps skipped because of the failure.
- `AnalyzeProgressiveEvent.complete`: delivers `DocumentGraphResponse` (`DocumentGraph` bytes in `graph`, plus `DocumentGraphResponse.typed` as `TypedDocumentResult` when `typed_result` is set).
- `AnalyzeProgressiveEvent.receipt`: follows `complete` on success and carries input identity and provenance digests.

## 3. `AnalyzeStream` with `grpcurl`

`AnalyzeStream` is bidirectional: the first message is `AnalyzeStreamHeader`, followed by one or more `AnalyzeDocument` messages. Because `AnalyzeDocument.text` is protobuf `bytes`, `grpcurl` JSON carries base64-encoded UTF-8 text. The third message below intentionally names a missing model (`"missing-model"`) to show a per-document `failure` inside a healthy stream, while the second sets `options.truncate` (`2`, right truncation) and `options.max_tokens` (`8`) to demonstrate `InputTokens.kept` and `InputTokens.truncated`:

```sh
grpcurl -plaintext -import-path "$proto" -proto turbo_analysis.proto -d @ \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeStream <<'EOF'
{"header": {"order": "ANALYZE_ORDER_INPUT"}}
{"document": {"id": "s1", "model": "potion-base-8M", "text": "U29sYXIgb3V0cHV0IHJvc2UgYWNyb3NzIHRoZSBncmlkLg=="}}
{"document": {"id": "s2", "model": "potion-base-8M", "text": "QmF0dGVyeSBzdG9yYWdlIGFuZCBncmlkIGludmVydGVycyBjdXQgcGVhayBkZW1hbmQgYWNyb3NzIG11bmljaXBhbCBtaWNyb2dyaWRzIGR1cmluZyBzdW1tZXIgaGVhdHdhdmVzIGFuZCB3aW50ZXIgc3Rvcm1zLg==", "options": {"truncate": 2, "max_tokens": 8}}}
{"document": {"id": "s3", "model": "missing-model", "text": "SWdub3JlZCBiZWNhdXNlIHRoZSBtb2RlbCBpcyBub3QgbG9hZGVkLg=="}}
EOF
```

`s1` answers with `vectors` and `tokens.truncated` false. `s2` answers with `vectors`, `tokens.kept` at most `8`, and `tokens.truncated` true. `s3` returns an `AnalyzeStreamResponse.failure` without interrupting `s1` or `s2`.

## 4. Python with `turboembed-proto`

In a fresh Python virtual environment at the checkout root, install the generator with `python -m pip install grpcio-tools==1.85.0 protobuf==7.36.2`. Build and install the matching wheel with `python -m pip install "$(python clients/python/build_wheel.py --proto-dir server/proto --out-dir target/quickstart-wheel)"`.

If your release includes the matching wheel, install it in a fresh virtual environment from PyPI with `python -m pip install turboembed-proto==<version>`, or from the release's assets with `python -m pip install turboembed_proto-*.whl` in their download directory.

Save the following example as `quickstart.py` and run `python quickstart.py` while the server is running. It calls both RPCs and also runs the `turbo-pii:pii` step.

```python
#!/usr/bin/env python3
"""Analyze documents with AnalyzeDocumentProgressive and AnalyzeStream
using the published turboembed_proto wheel.
"""

from __future__ import annotations

import os
import sys

import grpc
from turboembed_proto import turbo_analysis_pb2, turbo_analysis_pb2_grpc, turbo_typed_annotations_pb2

TEXT = "Grid storage grew quickly in Zurich. Batteries got cheaper for transit teams."
PII_TEXT = "Contact alice@example.com about invoice 42."


def run_progressive(stub, model: str) -> None:
    offsets = turbo_typed_annotations_pb2.OFFSET_MODE_CODE_POINT
    req = turbo_analysis_pb2.AnalyzePipelineRequest(
        doc_id="py-progressive-1",
        text=TEXT,
        offsets=offsets,
        profile="default-v1",
        model=model,
        typed_result=turbo_analysis_pb2.TypedResultOptions(offsets=offsets),
    )
    events = []
    complete = None
    receipt = None
    for event in stub.AnalyzeDocumentProgressive(req, timeout=60.0):
        kind = event.WhichOneof("event")
        events.append(kind)
        if kind == "step_failed":
            failed = event.step_failed
            raise AssertionError(f"step {failed.step_id} failed: {failed.failure.message}")
        if kind == "complete":
            complete = event.complete
        elif kind == "receipt":
            receipt = event.receipt
    assert "started" in events and "layers_ready" in events, f"unexpected events: {events}"
    assert complete is not None and complete.HasField("typed"), "missing typed result"
    assert receipt is not None, "missing processing receipt"

    typed = complete.typed
    text = typed.raw_text
    assert text == TEXT
    sentences = []
    tokens = []
    entities = []
    chunks = []
    chunk_vectors = []
    for layer in typed.layers:
        is_chunk_vec = (
            layer.HasField("anchor_layer")
            and layer.anchor_layer == "turbo:chunks"
            and layer.id.partition("<")[0] == "turbo:embeddings"
        )
        for ann in layer.annotations:
            slice_text = text[ann.spans[0].start : ann.spans[-1].end] if ann.spans else ""
            kind = ann.WhichOneof("value")
            if kind == "sentence":
                sentences.append(slice_text)
            elif kind == "token":
                tokens.append(slice_text)
            elif kind == "entity":
                entities.append((ann.entity.kind, slice_text))
            elif kind == "chunk":
                chunks.append((ann.chunk.level, ann.chunk.cut_reason, slice_text))
            elif kind == "vector" and is_chunk_vec:
                chunk_vectors.append((ann.vector.target_index, ann.vector.dim, ann.vector.empty))
    assert sentences and tokens and chunks and chunk_vectors, (
        f"incomplete typed layers: s={len(sentences)} t={len(tokens)} c={len(chunks)} v={len(chunk_vectors)}"
    )
    assert any(span == "Zurich" for _, span in entities), f"expected place entity in {entities}"
    assert any(not empty and dim > 0 for _, dim, empty in chunk_vectors), f"empty chunk vectors: {chunk_vectors}"
    print(
        f"progressive ok: sentences={len(sentences)} tokens={len(tokens)} "
        f"entities={entities} chunks={len(chunks)} chunk_vectors={len(chunk_vectors)}"
    )


def run_stream(stub, model: str) -> None:
    reqs = [
        turbo_analysis_pb2.AnalyzeStreamRequest(
            header=turbo_analysis_pb2.AnalyzeStreamHeader(
                order=turbo_analysis_pb2.ANALYZE_ORDER_INPUT,
            )
        ),
        turbo_analysis_pb2.AnalyzeStreamRequest(
            document=turbo_analysis_pb2.AnalyzeDocument(
                id="s1",
                model=model,
                text=b"Solar output rose across the grid.",
            )
        ),
        turbo_analysis_pb2.AnalyzeStreamRequest(
            document=turbo_analysis_pb2.AnalyzeDocument(
                id="s2",
                model=model,
                text=(
                    b"Battery storage and grid inverters cut peak demand across municipal "
                    b"microgrids during summer heatwaves and winter storms."
                ),
                options=turbo_analysis_pb2.AnalyzeOptions(truncate=2, max_tokens=8),
            )
        ),
        turbo_analysis_pb2.AnalyzeStreamRequest(
            document=turbo_analysis_pb2.AnalyzeDocument(
                id="s3",
                model="missing-model",
                text=b"Ignored because the model is not loaded.",
            )
        ),
    ]
    responses = list(stub.AnalyzeStream(iter(reqs), timeout=60.0))
    ids = [resp.id for resp in responses]
    assert ids == ["s1", "s2", "s3"], f"unexpected response IDs: {ids}"
    by_id = {resp.id: resp for resp in responses}
    assert by_id["s1"].WhichOneof("outcome") == "vectors"
    assert not by_id["s1"].vectors.tokens.truncated
    assert by_id["s2"].WhichOneof("outcome") == "vectors"
    assert by_id["s2"].vectors.tokens.truncated
    assert 0 < by_id["s2"].vectors.tokens.kept <= 8
    assert by_id["s3"].WhichOneof("outcome") == "failure"
    print(
        f"stream ok: s1_kept={by_id['s1'].vectors.tokens.kept} "
        f"s2_kept={by_id['s2'].vectors.tokens.kept} s2_truncated={by_id['s2'].vectors.tokens.truncated} "
        f"s3_error={by_id['s3'].failure.message}"
    )


def run_pii(stub) -> None:
    offsets = turbo_typed_annotations_pb2.OFFSET_MODE_CODE_POINT
    req = turbo_analysis_pb2.AnalyzePipelineRequest(
        doc_id="py-pii-1",
        text=PII_TEXT,
        offsets=offsets,
        steps=["turbo-pii:pii"],
        typed_result=turbo_analysis_pb2.TypedResultOptions(offsets=offsets),
    )
    complete = None
    for event in stub.AnalyzeDocumentProgressive(req, timeout=60.0):
        kind = event.WhichOneof("event")
        if kind == "step_failed":
            raise AssertionError(f"step failed: {event.step_failed}")
        if kind == "complete":
            complete = event.complete
    assert complete is not None and complete.HasField("typed")
    typed = complete.typed
    assert typed.raw_text == "" and typed.withheld_text_len == len(PII_TEXT)
    findings = []
    for layer in typed.layers:
        if layer.id != "turbo:pii":
            continue
        for ann in layer.annotations:
            if ann.WhichOneof("value") == "pii":
                assert ann.pii.value.WhichOneof("form") == "withheld"
                findings.append((ann.pii.kind_ref.WhichOneof("kind"), ann.pii.kind_ref.builtin, ann.pii.confidence))
    assert findings, "expected withheld PII findings"
    print(f"pii ok: raw_text_len={len(typed.raw_text)} withheld_text_len={typed.withheld_text_len} findings={findings}")


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TURBO_KSERVE_SMOKE_ADDR", "127.0.0.1:8081")
    model = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("TURBO_KSERVE_MODEL", "potion-base-8M")
    with grpc.insecure_channel(target) as channel:
        stub = turbo_analysis_pb2_grpc.AnalysisServiceStub(channel)
        run_progressive(stub, model)
        run_stream(stub, model)
        run_pii(stub)


if __name__ == "__main__":
    main()
```

## 5. Adding a step list (`turbo-pii:pii`)

Explicit `steps` override `profile`. Running `turbo-pii:pii` populates the `turbo:pii` layer; by default, the server withholds both `TypedDocumentResult.raw_text` (setting `TypedDocumentResult.withheld_text_len`) and each `PiiMention` value (`PiiValue.withheld`), while returning `PiiMention.kind_ref`, `PiiMention.confidence`, and finding spans:

```sh
grpcurl -plaintext -import-path "$proto" -proto turbo_analysis.proto \
    -d '{"doc_id": "pii-1",
         "text": "Contact alice@example.com about invoice 42.",
         "offsets": "OFFSET_MODE_CODE_POINT",
         "steps": ["turbo-pii:pii"],
         "typed_result": {"offsets": "OFFSET_MODE_CODE_POINT"}}' \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

## 6. Where to go next

- [grpc.md](grpc.md) for server flags, TLS, metrics, and graceful shutdown.
- [grpc-analysis.md](grpc-analysis.md) for profiles, step dependency rules, PII value release policies, and full `AnalyzeStream` semantics.
- [grpc-inspect.md](grpc-inspect.md) for `InspectDocumentGraph`, `InspectDocumentWindow`, `ProjectChunks`, and `FormatDocument`.
- [grpc-search.md](grpc-search.md) for `TurboSearchService` hybrid indexing and retrieval.
- [kserve.md](kserve.md) for Open Inference Protocol `ModelInfer`, reranking, and extractive QA.
- [setup/release-archive.md](setup/release-archive.md) for unpacking and verifying the release binaries and proto files.
