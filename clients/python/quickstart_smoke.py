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
