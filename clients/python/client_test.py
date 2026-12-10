#!/usr/bin/env python3
"""The turboembed client library, installed from its wheel, against a real
turbo-kserve (issue #2443).

server/tests/python_client.rs starts the servers and runs this file with
the packaged wheels' interpreter, isolated (`python -I`) so the source tree
beside it cannot stand in for the wheel:

    python -I client_test.py PLAIN_ADDR TOKEN TLS_PORT CERT_DIR

PLAIN_ADDR serves `embed` (the tiny BERT bundle) and `rerank` (a tiny
cross-encoder) and wants TOKEN as a bearer token; TLS_PORT on localhost
serves `embed` over TLS that wants a client certificate. CERT_DIR holds
ca.pem, client.pem and client.key. Each check compares the wrapper's
answer with the generated stubs' own call on the same server.
"""

from __future__ import annotations

import math
import pathlib
import struct
import sys
import threading
import time

import grpc
import turboembed
import turboembed_proto
from turboembed import Client, Embeddings, StepFailed, Tls, TurboError
from turboembed_proto import (
    open_inference_grpc_pb2 as kserve,
    turbo_analysis_pb2 as analysis,
    turbo_rerank_highlight_pb2 as rerank_pb,
    turbo_typed_annotations_pb2 as typed,
)

EMBED, RERANK = "embed", "rerank"
CODE_POINT = typed.OFFSET_MODE_CODE_POINT
RELEASE = 20.0
TEXTS = ["hello from python", "Grüße 😀 aus dem Büro", "東京の会議は午後です", "a"]


def refused(call, code: grpc.StatusCode, turbo_code: int | None = None, field: int | None = None) -> TurboError:
    try:
        call()
    except TurboError as err:
        assert err.code == code, f"refused {err.code}, not {code}: {err}"
        if turbo_code is not None:
            assert err.turbo_code == turbo_code, f"turbo code {err.turbo_code}, not {turbo_code}: {err}"
        if field is not None:
            assert err.field == field, f"field {err.field}, not {field}: {err}"
        assert isinstance(err.__cause__, grpc.RpcError)
        return err
    raise AssertionError(f"expected {code} from {call}")


def local_refusal(call, kind=ValueError) -> None:
    try:
        call()
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__} from {call}")


def raw_infer(client: Client, texts: list[str], role: str | None = None):
    req = kserve.ModelInferRequest(model_name=EMBED)
    if role:
        req.parameters["prompt_role"].string_param = role
    tensor = req.inputs.add(name="texts", datatype="BYTES", shape=[len(texts)])
    tensor.contents.bytes_contents.extend(t.encode() for t in texts)
    return client.inference.ModelInfer(req, timeout=30)


def check_installed_wheel() -> None:
    here = pathlib.Path(__file__).resolve().parent
    installed = pathlib.Path(turboembed.__file__).resolve()
    assert here not in installed.parents, f"turboembed came from the source tree: {installed}"
    assert turboembed.__version__ == turboembed_proto.__version__, (
        f"client {turboembed.__version__} over stubs {turboembed_proto.__version__}"
    )


def check_local_refusals() -> None:
    for target in ["http://10.0.0.5:8001", "kserve.example.com:8001", "[2001:db8::1]:8001", "0.0.0.0:1"]:
        local_refusal(lambda t=target: Client(t, token="secret"))
    for target in ["127.0.0.1:1", "localhost:1", "http://[::1]:1", "https://kserve.example.com:443"]:
        Client(target, token="secret").close()
    local_refusal(lambda: Client("127.0.0.1:1", token="  "))
    local_refusal(lambda: Client("127.0.0.1:1", priority="urgent"))
    local_refusal(lambda: Client("http://127.0.0.1:1", tls=Tls()))
    local_refusal(lambda: Client("dns:///127.0.0.1:1"))
    local_refusal(lambda: Client("127.0.0.1:1/path"))
    local_refusal(lambda: Client("127.0.0.1:1", timeout=0))
    local_refusal(lambda: Client("127.0.0.1:1", timeout=math.inf))
    local_refusal(lambda: Client("127.0.0.1:1", timeout="5"))
    local_refusal(lambda: Client("127.0.0.1:1", token=123), TypeError)
    local_refusal(lambda: Client("127.0.0.1:1", max_message_bytes=0))
    local_refusal(lambda: Tls(certificate_chain=b"pem"))
    with Client("127.0.0.1:1") as c:
        local_refusal(lambda: c.embed(EMBED, ["x"], role="title"))
        local_refusal(lambda: c.embed(EMBED, ["x"], priority="urgent"))
        local_refusal(lambda: c.embed(EMBED, ["x", "y"], batch_size=0))
        local_refusal(lambda: c.embed(EMBED, ["x"], dim=-1))
        local_refusal(lambda: c.embed(EMBED, ["x", b"y"]), TypeError)
        local_refusal(lambda: c.rerank("q", ["a", "b"], model=RERANK, doc_ids=["only one"]))
        local_refusal(lambda: c.rerank("q", ["a"], model=RERANK, highlights="best"))
        local_refusal(lambda: c.rerank("q", ["a"], model=RERANK, highlights=1))
        local_refusal(lambda: c.rerank("q", ["a"], model=RERANK, top_k=2**32))
        local_refusal(lambda: c.rerank(123, ["a"], model=RERANK), TypeError)
        local_refusal(lambda: c.embed(EMBED, {"a": 1}), TypeError)
        local_refusal(lambda: c.embed(123, ["x"]), TypeError)
        local_refusal(lambda: c.embed(EMBED, ["x"], max_tokens=2**32))
        # 0 is the wire's "server default"; a caller asks for that by
        # leaving the argument out, so an explicit 0 is a mistake.
        local_refusal(lambda: c.embed(EMBED, ["x"], dim=0))
        local_refusal(lambda: c.embed(EMBED, ["x"], max_tokens=0))
        for name in ["top_k", "max_snippets", "query_tokens", "max_tokens"]:
            local_refusal(lambda n=name: c.rerank("q", ["a"], model=RERANK, **{n: 0}))
            local_refusal(lambda n=name: c.rerank("q", ["a"], model=RERANK, **{n: 1.5}))
        local_refusal(lambda: c.rerank("q", ["a"], model=RERANK, embed_model=5), TypeError)
        local_refusal(lambda: c.analyze(b"text"), TypeError)
        local_refusal(lambda: c.analyze("text", doc_id=None), TypeError)
        local_refusal(lambda: c.analyze("text", steps=["a", 1]), TypeError)
        local_refusal(lambda: c.analyze("text", profile=1), TypeError)
        empty = c.embed(EMBED, [])
        assert len(empty) == 0 and empty.raw == b"" and list(empty) == [], "an empty batch is no call"
        # 0 is not a deadline gRPC expires: a fast server still answers.
        # Negative is already spent and is left for the channel to expire.
        local_refusal(lambda: c.embed(EMBED, ["x"], timeout=0))
        local_refusal(lambda: c.embed(EMBED, ["x"], timeout=0.0))
        local_refusal(lambda: c.embed(EMBED, [], timeout=0))
        local_refusal(lambda: c.rerank("q", ["a"], model=RERANK, timeout=0))
        local_refusal(lambda: c.analyze("text", timeout=0))
        local_refusal(lambda: c.ready(timeout=0))
        local_refusal(lambda: c.inference.ServerReady(kserve.ServerReadyRequest(), timeout=0))
        local_refusal(lambda: c.analysis.Capabilities(analysis.CapabilitiesRequest(), timeout=0))
        # grpcio ends an infinite or NaN deadline at once, and a str or a
        # bool is not a number of seconds: refused before anything is sent.
        for bad in (math.inf, -math.inf, math.nan):
            local_refusal(lambda t=bad: c.embed(EMBED, ["x"], timeout=t))
            local_refusal(lambda t=bad: c.embed(EMBED, [], timeout=t))
            local_refusal(lambda t=bad: c.analyze("text", timeout=t))
            local_refusal(lambda t=bad: c.ready(timeout=t))
            local_refusal(lambda t=bad: c.inference.ServerReady(kserve.ServerReadyRequest(), timeout=t))
        for bad in ("1", True):
            local_refusal(lambda t=bad: c.rerank("q", ["a"], model=RERANK, timeout=t), TypeError)
            local_refusal(lambda t=bad: c.ready(timeout=t), TypeError)
        local_refusal(lambda: c.embed(EMBED, [], role="title"))
        local_refusal(lambda: c.embed(EMBED, [], dim=-1))
        local_refusal(lambda: c.embed(EMBED, [], batch_size=0))
        local_refusal(lambda: c.embed(EMBED, [], priority="urgent"))
    for name in ("chat", "complete", "completion", "completions"):
        assert not hasattr(Client, name), f"the client has a {name} method"
    closed = Client("127.0.0.1:1")
    closed.close()
    local_refusal(lambda: closed.ready())
    local_refusal(lambda: closed.capabilities())
    local_refusal(lambda: closed.embed(EMBED, ["x"]))
    local_refusal(lambda: closed.embed(EMBED, []))
    local_refusal(lambda: closed.rerank("q", [], model=RERANK))
    local_refusal(lambda: closed.analyze("text"))
    local_refusal(lambda: closed.analysis.Capabilities(analysis.CapabilitiesRequest(), timeout=5))


class _FakeInference:
    def __init__(self, response) -> None:
        self._response = response

    def ModelInfer(self, request, timeout=None, metadata=None):
        return self._response


class _FakeAnalysis:
    def __init__(self, rerank_response=None, events=()) -> None:
        self._rerank_response = rerank_response
        self._events = events

    def RerankAndHighlight(self, request, timeout=None, metadata=None):
        return self._rerank_response

    def AnalyzeDocumentProgressive(self, request, timeout=None):
        return iter(self._events)


def _embed_response(arm: str):
    response = kserve.ModelInferResponse(model_name=EMBED)
    response.outputs.add(name="vectors", datatype="FP32", shape=[1, 2])
    response.raw_output_contents.append(b"\x00\x00\x00\x00" * 2)
    setattr(response.parameters["input_tokens"], arm, "many" if arm == "string_param" else 3)
    return response


def _tensor(name: str, datatype: str, shape: list[int], raw: bytes | None):
    """One ModelInfer answer, or none of its raw bytes when `raw` is None."""
    response = kserve.ModelInferResponse(model_name=EMBED)
    response.outputs.add(name=name, datatype=datatype, shape=shape)
    if raw is not None:
        response.raw_output_contents.append(raw)
    return response


def check_malformed_responses() -> None:
    """Answers this client cannot read are refused, never silently taken."""
    with Client("127.0.0.1:1") as client:
        client.inference = _FakeInference(_embed_response("string_param"))
        try:
            client.embed(EMBED, ["x"])
        except TurboError as err:
            assert "input_tokens" in str(err), err
        else:
            raise AssertionError("a string input_tokens was counted as 0")

        client.inference = _FakeInference(_embed_response("int64_param"))
        assert client.embed(EMBED, ["x"]).input_tokens == 3, "the int64 answer still counts"

        utf8_ranking = rerank_pb.RerankAndHighlightResponse(offsets=typed.OFFSET_MODE_UTF8)
        client.analysis = _FakeAnalysis(rerank_response=utf8_ranking)
        local_refusal(lambda: client.rerank("q", ["a passage"], model=RERANK), TurboError)

        complete = analysis.AnalyzeProgressiveEvent(
            complete=analysis.DocumentGraphResponse(
                typed=typed.TypedDocumentResult(raw_text="hello", offsets=CODE_POINT)
            )
        )
        client.analysis = _FakeAnalysis(events=[complete])
        local_refusal(lambda: client.analyze("hello"), TurboError)

        receipt = analysis.AnalyzeProgressiveEvent()
        receipt.receipt.SetInParent()
        utf8_typed = typed.TypedDocumentResult(raw_text="hello", offsets=typed.OFFSET_MODE_UTF8)
        utf8_complete = analysis.AnalyzeProgressiveEvent(
            complete=analysis.DocumentGraphResponse(typed=utf8_typed)
        )
        client.analysis = _FakeAnalysis(events=[utf8_complete, receipt])
        local_refusal(lambda: client.analyze("hello"), TurboError)

        client.analysis = _FakeAnalysis(events=[complete, receipt])
        document = client.analyze("hello")
        assert document.receipt is not None, "a complete stream with its receipt still answers"

        # Embed answers that are not FP32 `vectors` of shape [batch, dim],
        # dim > 0. A width of 2 named `scores` is class logits.
        float_row = struct.pack("<2f", 1.0, 2.0)
        client.inference = _FakeInference(_tensor("scores", "FP32", [1, 2], float_row))
        try:
            client.embed(EMBED, ["x"])
        except TurboError as err:
            assert "scores" in str(err), err
        else:
            raise AssertionError("class logits named scores were returned as vectors")
        for bad in [
            _tensor("scores", "FP32", [1, 2], float_row),
            _tensor("scores", "FP32", [1, 1], struct.pack("<f", 0.5)),
            _tensor("vectors", "FP64", [1, 2], float_row),
            _tensor("vectors", "FP32", [1], float_row),
            _tensor("vectors", "FP32", [2, 2], float_row + float_row),
            _tensor("vectors", "FP32", [1, 0], b""),
            _tensor("vectors", "FP32", [1, 2], b"\x00\x00\x00\x00"),
            _tensor("vectors", "FP32", [1, 2], None),
        ]:
            client.inference = _FakeInference(bad)
            local_refusal(lambda: client.embed(EMBED, ["x"]), TurboError)
        two = _tensor("vectors", "FP32", [1, 2], float_row)
        two.outputs.add(name="scores", datatype="FP32", shape=[1, 2])
        client.inference = _FakeInference(two)
        local_refusal(lambda: client.embed(EMBED, ["x"]), TurboError)

        class _Capture:
            def __init__(self) -> None:
                self.requests = []
                self.timeouts = []

            def ModelInfer(self, request, timeout=None, metadata=None):
                self.requests.append(request)
                self.timeouts.append(timeout)
                n = len(request.inputs[0].contents.bytes_contents)
                response = kserve.ModelInferResponse(model_name=EMBED)
                response.outputs.add(name="vectors", datatype="FP32", shape=[n, 2])
                response.raw_output_contents.append(struct.pack("<2f", 1.0, -1.0) * n)
                return response

        client.inference = cap = _Capture()
        one = client.embed(EMBED, "")
        assert len(one) == 1 and one[0] == [1.0, -1.0], "an empty string is one text"
        assert cap.requests[0].inputs[0].contents.bytes_contents == [b""]
        pair = client.embed(EMBED, ["", "a"], batch_size=2)
        assert len(pair) == 2 and cap.requests[1].inputs[0].contents.bytes_contents == [b"", b"a"]
        assert client.embed(EMBED, ["x"], timeout=-1)[0] == [1.0, -1.0]
        assert cap.timeouts[-1] == -1, "a negative timeout is left for gRPC to expire"
        sent = len(cap.requests)
        local_refusal(lambda: client.embed(EMBED, ["x"], timeout=0))
        assert len(cap.requests) == sent, "timeout 0 was sent"


def check_result_types() -> None:
    """The error sentinels and the result types' own edges."""
    for err in [TurboError("x", turbo_code=0, field=0), TurboError("x")]:
        assert (err.turbo_code, err.field) == (None, None), "0 and absent are both None"
    local_refusal(lambda: StepFailed([]))
    vectors = Embeddings(EMBED, 2, struct.pack("<4f", 1.0, 2.0, 3.0, 4.0), 0, 0)
    assert vectors[1] == vectors[-1] == [3.0, 4.0] and vectors[0:1] == [[1.0, 2.0]]

    class Index:
        def __index__(self) -> int:
            return 1

    assert vectors[Index()] == [3.0, 4.0], "an integer-like index"
    for bad in [True, 1.0, "1", None]:
        local_refusal(lambda b=bad: vectors[b], TypeError)
    local_refusal(lambda: vectors[2], IndexError)
    empty = Embeddings(EMBED, 0, b"", 0, 0)
    assert (len(empty), empty.dim, empty.vectors) == (0, 0, [])


class _RpcError(grpc.RpcError):
    def __init__(self, code: grpc.StatusCode, turbo_code: int, field: int = 0) -> None:
        self._code, self._trailers = code, [("turbo-code", str(turbo_code)), ("turbo-field", str(field))]

    def code(self):
        return self._code

    def details(self):
        return "refused by the fake"

    def trailing_metadata(self):
        return self._trailers


class _ResizedModel:
    """A model whose declared max_batch is ``limits[0]`` at first read and
    ``limits[1]`` after (a reload; ``None`` declares none), that takes at
    most ``accepts`` texts a call and answers each text "n" with [n, -n]."""

    def __init__(self, limits: list[str | None], accepts: int) -> None:
        self.limits, self.accepts, self.reads, self.batches = limits, accepts, 0, []

    def ModelMetadata(self, request, timeout=None, metadata=None):
        limit = self.limits[min(self.reads, len(self.limits) - 1)]
        self.reads += 1
        properties = {} if limit is None else {"model_info.max_batch": limit}
        return kserve.ModelMetadataResponse(name=request.name, properties=properties)

    def ModelInfer(self, request, timeout=None, metadata=None):
        rows = [int(t) for t in request.inputs[0].contents.bytes_contents]
        self.batches.append(len(rows))
        if len(rows) > self.accepts:
            raise _RpcError(grpc.StatusCode.OUT_OF_RANGE, 771, 0)
        response = kserve.ModelInferResponse(model_name=request.model_name)
        response.outputs.add(name="vectors", datatype="FP32", shape=[len(rows), 2])
        response.raw_output_contents.append(b"".join(struct.pack("<2f", n, -n) for n in rows))
        return response


def _capacity_refusal(client: Client, texts: list[str]) -> TurboError:
    try:
        client.embed(EMBED, texts)
    except TurboError as err:
        assert err.turbo_code == 771 and err.field is None and isinstance(err.__cause__, _RpcError), err
        return err
    raise AssertionError("the over-capacity batch was answered")


def check_batch_refresh() -> None:
    """A batch limit that shrank under a reload is read again once, and
    a model that declares none is refused instead of sent everything."""
    texts = [str(n) for n in range(5)]
    want = [[float(n), -float(n)] for n in range(5)]
    with Client("127.0.0.1:1") as client:
        client.inference = model = _ResizedModel(["4", "2"], accepts=2)
        assert client.embed(EMBED, texts).vectors == want
        assert (model.reads, model.batches) == (2, [4, 2, 2, 1]), (model.reads, model.batches)
        assert client.embed(EMBED, texts).vectors == want and model.reads == 2, "the new limit is kept"

        client.inference = model = _ResizedModel(["2"], accepts=2)
        local_refusal(lambda: client.embed(EMBED, texts, batch_size=3), TurboError)
        assert (model.reads, model.batches) == (0, [3]), "a caller's batch_size is not second-guessed"

        # Refused for a reason other than the limit, which has not changed.
        client._max_batch.clear()
        client.inference = model = _ResizedModel(["4"], accepts=2)
        _capacity_refusal(client, texts)
        assert (model.reads, model.batches) == (2, [4]), (model.reads, model.batches)
        client.inference = model = _ResizedModel(["4"], accepts=0)
        _capacity_refusal(client, ["1"])
        assert (model.reads, model.batches) == (0, [1]), "one text has no batch limit to read"

        for declared in [None, "", "0", "many"]:
            client._max_batch.clear()
            client.inference = model = _ResizedModel([declared], accepts=5)
            try:
                client.embed(EMBED, texts)
            except TurboError as err:
                assert "batch_size" in str(err) and model.batches == [], (err, model.batches)
            else:
                raise AssertionError(f"max_batch {declared!r} sent the texts")
            assert client.embed(EMBED, texts, batch_size=5).vectors == want, "batch_size says how many"


def _ranking(*results, offsets=CODE_POINT):
    response = rerank_pb.RerankAndHighlightResponse(offsets=offsets)
    for index, doc_id, highlights in results:
        r = response.results.add(input_index=index, doc_id=doc_id, calibrated_probability=0.5)
        for start, end, surface in highlights:
            r.highlights.add(span_start=start, span_end=end, surface=surface, score=1.0)
    return response


def check_rerank_invariants() -> None:
    """Each passage ranked once, its doc_id echoed, and each highlight a
    non-empty span inside its passage that is the passage's own text."""
    passages, ids = ["Café 🚀 reset", "other"], ["a", "b"]
    good = _ranking((1, "b", []), (0, "a", [(7, 12, "reset")]))
    with Client("127.0.0.1:1") as client:
        client.analysis = _FakeAnalysis(rerank_response=good)
        got = client.rerank("q", passages, model=RERANK, doc_ids=ids, highlights=True)
        assert [(r.index, r.doc_id, r.text) for r in got] == [(1, "b", "other"), (0, "a", passages[0])]
        assert [(h.start, h.end, h.text) for h in got[1].highlights] == [(7, 12, "reset")]
        for bad in [
            _ranking((0, "a", [])),
            _ranking((0, "a", []), (0, "a", [])),
            _ranking((0, "a", []), (2, "b", [])),
            _ranking((0, "a", []), (1, "x", [])),
            _ranking((0, "a", [(7, 13, "reset!")]), (1, "b", [])),
            _ranking((0, "a", [(7, 12, "rese")]), (1, "b", [])),
            _ranking((0, "a", [(7, 7, "")]), (1, "b", [])),
            _ranking((0, "a", [(6, 11, "reset")]), (1, "b", [])),
        ]:
            client.analysis = _FakeAnalysis(rerank_response=bad)
            local_refusal(lambda: client.rerank("q", passages, model=RERANK, doc_ids=ids), TurboError)


def _analysis_events(result, failed: bool = False, receipt: bool = True) -> list:
    events = []
    if failed:
        failure = analysis.AnalysisStepFailure(
            step_id="turbo:example", failure=analysis.AnalyzeFailure(turbo_code=771, message="too long")
        )
        events.append(analysis.AnalyzeProgressiveEvent(step_failed=failure))
    if result is not None:
        events.append(analysis.AnalyzeProgressiveEvent(complete=analysis.DocumentGraphResponse(typed=result)))
    if receipt:
        events.append(analysis.AnalyzeProgressiveEvent(receipt=typed.ProcessingReceipt()))
    return events


def _typed(text: str, *fragments, withheld: int | None = None):
    result = typed.TypedDocumentResult(raw_text=text, offsets=CODE_POINT)
    if withheld is not None:
        result.withheld_text_len = withheld
    layer = result.layers.add(id="tokens")
    for start, end, outcome in fragments:
        ann = layer.annotations.add()
        ann.token.surface = text[start:end]
        ann.spans.add(start=start, end=end, outcome=outcome)
    return result


def check_document_invariants() -> None:
    """Spans inside the text (or the withheld text's length) with an
    outcome; a failed step keeps the document the other steps made."""
    exact, widened = typed.SPAN_OUTCOME_EXACT, typed.SPAN_OUTCOME_WIDENED
    with Client("127.0.0.1:1") as client:
        client.analysis = _FakeAnalysis(events=_analysis_events(_typed("Grüße 😀", (0, 5, exact), (6, 7, widened))))
        doc = client.analyze("Grüße 😀")
        assert [(s.text, s.exact) for s in doc.tokens()] == [("Grüße", True), ("😀", False)]
        client.analysis = _FakeAnalysis(events=_analysis_events(_typed("", (0, 9, exact), withheld=9)))
        assert [s.text for s in client.analyze("withheld!").tokens()] == [""], "a withheld text is empty"
        for bad in [
            _typed("hello", (0, 6, exact)),
            _typed("hello", (3, 2, exact)),
            _typed("hello", (0, 5, typed.SPAN_OUTCOME_UNSPECIFIED)),
            _typed("", (0, 10, exact), withheld=9),
        ]:
            client.analysis = _FakeAnalysis(events=_analysis_events(bad))
            local_refusal(lambda: client.analyze("hello"), TurboError)

        client.analysis = _FakeAnalysis(events=_analysis_events(_typed("hello", (0, 5, exact)), failed=True))
        try:
            client.analyze("hello")
        except StepFailed as err:
            assert (err.turbo_code, err.field, err.code) == (771, None, None), err
            assert err.document is not None and [s.text for s in err.document.tokens()] == ["hello"]
        else:
            raise AssertionError("a failed step was not raised")
        for events in [_analysis_events(None, failed=True), _analysis_events(_typed("hello"), True, receipt=False)]:
            client.analysis = _FakeAnalysis(events=events)
            try:
                client.analyze("hello")
            except StepFailed as err:
                assert err.document is None, "a document without its receipt is incomplete"
            else:
                raise AssertionError("a failed step was not raised")


def check_tokens(addr: str, token: str) -> None:
    with Client(addr) as anonymous:
        refused(lambda: anonymous.embed(EMBED, TEXTS), grpc.StatusCode.UNAUTHENTICATED)
        try:
            anonymous.analysis.Capabilities(analysis.CapabilitiesRequest(), timeout=10)
        except grpc.RpcError as err:
            assert err.code() == grpc.StatusCode.UNAUTHENTICATED, err
        else:
            raise AssertionError("a raw call without a token was answered")
    with Client(addr, token="not-the-token") as wrong:
        refused(lambda: wrong.capabilities(), grpc.StatusCode.UNAUTHENTICATED)
    with Client(addr, token=token) as client:
        caps = client.analysis.Capabilities(analysis.CapabilitiesRequest(), timeout=10)
        assert {b.name for b in caps.bundles} == {EMBED, RERANK}, caps.bundles
        assert client.ready() and client.ready(EMBED) and client.ready(RERANK)
        assert client.capabilities() == caps


def check_embed(client: Client) -> None:
    got = client.embed(EMBED, TEXTS)
    raw = raw_infer(client, TEXTS)
    assert got.raw == raw.raw_output_contents[0], "vectors differ from ModelInfer's bytes"
    assert (len(got), got.dim, got.model) == (len(TEXTS), 32, EMBED), got
    assert got.input_tokens == raw.parameters["input_tokens"].int64_param > 0
    assert got.truncated_rows == 0
    for row in got:
        assert len(row) == 32 and abs(math.sqrt(sum(v * v for v in row)) - 1.0) < 1e-4, "not L2-normalized"
    assert got[-1] == got.vectors[3] and got[1:3] == got.vectors[1:3]
    one = client.embed(EMBED, TEXTS[1])
    assert len(one) == 1 and one[0] == got[1], "a single str is one text"

    query = client.embed(EMBED, TEXTS, role="query")
    assert query.raw == raw_infer(client, TEXTS, "PROMPT_QUERY").raw_output_contents[0]
    assert query.raw != got.raw and query.input_tokens > got.input_tokens, "the query prefix was not sent"
    assert client.embed(EMBED, TEXTS, role="none", normalize="l2", truncate="right").raw == got.raw
    unnormalized = client.embed(EMBED, TEXTS, normalize="none")
    assert unnormalized.raw != got.raw, "normalize was not sent"
    cut = client.embed(EMBED, ["one two three four five six seven eight nine ten"], max_tokens=4)
    assert cut.truncated_rows == 1 and cut.input_tokens == 4, (cut.truncated_rows, cut.input_tokens)

    refused(lambda: client.embed(EMBED, TEXTS, dim=16), grpc.StatusCode.UNIMPLEMENTED, 513, 6)
    refused(lambda: client.embed(EMBED, TEXTS, dim=64), grpc.StatusCode.INVALID_ARGUMENT, 256, 6)
    missing = refused(lambda: client.embed("no-such-model", TEXTS, batch_size=8), grpc.StatusCode.NOT_FOUND)
    assert missing.turbo_code == 1280 and missing.field is None, (missing.turbo_code, missing.field)
    refused(lambda: client.embed(EMBED, ["x"], max_tokens=1), grpc.StatusCode.INVALID_ARGUMENT, 256, 2)
    long = ["one two three four five six"]
    refused(lambda: client.embed(EMBED, long, truncate="none", max_tokens=4), grpc.StatusCode.OUT_OF_RANGE, 771)


def check_batches(client: Client) -> None:
    texts = [f"document number {i} about grid storage" for i in range(130)]
    limit = int(client.model_info(EMBED)["model_info.max_batch"])
    assert limit == 64, f"the tiny bundle's max_batch is {limit}"
    parts = [raw_infer(client, texts[at : at + limit]).raw_output_contents[0] for at in range(0, 130, limit)]
    got = client.embed(EMBED, texts, priority="bulk")
    assert len(got) == 130 and got.raw == b"".join(parts), "split batches differ from the server's own"
    assert client.embed(EMBED, texts, batch_size=50).raw == got.raw
    refused(lambda: client.embed(EMBED, texts, batch_size=130), grpc.StatusCode.OUT_OF_RANGE, 771)


def check_deadlines(addr: str, token: str) -> None:
    # A deadline already spent is refused before anything is sent; a tiny
    # positive one is not, as gRPC rounds deadlines up to the millisecond.
    with Client(addr, token=token) as client:
        refused(lambda: client.embed(EMBED, TEXTS, timeout=-1), grpc.StatusCode.DEADLINE_EXCEEDED)
        refused(lambda: client.analyze("text", timeout=-1), grpc.StatusCode.DEADLINE_EXCEEDED)
    # A stream whose requests never come waits until its deadline, so this
    # call ends only by the client's default deadline, or by the release
    # after RELEASE seconds when no deadline was applied.
    release = threading.Event()

    def held():
        release.wait(RELEASE)
        return
        yield

    with Client(addr, token=token, timeout=0.5) as hurried:
        started = time.monotonic()
        try:
            list(hurried.analysis.AnalyzeStream(held()))
        except grpc.RpcError as err:
            assert err.code() == grpc.StatusCode.DEADLINE_EXCEEDED, err
        else:
            raise AssertionError("the client's default deadline was not applied to a raw call")
        finally:
            release.set()
        assert time.monotonic() - started < RELEASE, "the stream outlived the client's deadline"
        assert hurried.ready(timeout=30), "a call's own deadline replaces the client's"


PASSAGES = [
    "Gardening tips for spring tomatoes. Water the plants daily.",
    "Café 🚀 note. To reset a password, open Settings and choose Security.",
    "Battery storage cut peak demand across municipal microgrids.",
    "Password reset steps: open Settings, then Security, then Reset.",
]


def check_rerank(client: Client) -> None:
    query = "how do I reset my password"
    ids = [f"d{i}" for i in range(len(PASSAGES))]
    got = client.rerank(query, PASSAGES, model=RERANK, doc_ids=ids)
    req = rerank_pb.RerankAndHighlightRequest(
        query=query,
        rerank_model=RERANK,
        offsets=CODE_POINT,
        highlight_mode=rerank_pb.RERANK_HIGHLIGHT_MODE_NONE,
    )
    for doc_id, text in zip(ids, PASSAGES, strict=True):
        req.candidates.add(doc_id=doc_id, text=text)
    raw = client.analysis.RerankAndHighlight(req, timeout=30)
    assert [(r.index, r.doc_id, r.logit, r.probability) for r in got] == [
        (r.input_index, r.doc_id, r.raw_logit, r.calibrated_probability) for r in raw.results
    ], "the ranking differs from RerankAndHighlight's"
    assert sorted(r.index for r in got) == list(range(len(PASSAGES)))
    assert all(r.text == PASSAGES[r.index] and r.doc_id == ids[r.index] for r in got)
    assert [r.probability for r in got] == sorted((r.probability for r in got), reverse=True)
    assert all(0.0 <= r.probability <= 1.0 and not r.highlights for r in got)
    assert client.rerank(query, [], model=RERANK) == []
    refused(lambda: client.rerank(query, PASSAGES, model=EMBED), grpc.StatusCode.UNIMPLEMENTED, 513)

    lit = client.rerank(query, PASSAGES, model=RERANK, highlights="range_pool", embed_model=EMBED, top_k=4)
    spans = [(r.text, h) for r in lit for h in r.highlights]
    assert spans, "no highlights came back"
    for text, h in spans:
        # Code points of the passage: past the emoji, a UTF-8 or UTF-16
        # offset would land on other characters.
        assert text[h.start : h.end] == h.text and h.text, (h, text)


def check_analyze(client: Client) -> None:
    text = "Grüße 😀 aus dem Büro.\n\n東京の会議は 🙂 午後です。\n\nThe team meets in Zürich next week."
    doc = client.analyze(text, profile="default-v1", model=EMBED, doc_id="py-doc")
    assert doc.text == text and doc.doc_id == "py-doc", (doc.doc_id, doc.text)
    assert doc.graph and doc.receipt is not None, "no graph or no receipt"
    assert doc.proto.offsets == CODE_POINT
    tokens, sentences = doc.tokens(), doc.sentences()
    assert tokens and sentences, doc
    for span in doc.spans():
        assert 0 <= span.start <= span.end <= len(text) and span.text == text[span.start : span.end]
    assert all(t.text == t.annotation.token.surface for t in tokens)
    assert all(s.text == s.annotation.sentence.text for s in sentences)
    assert "Zürich" in [e.text for e in doc.entities()], doc.entities()
    assert all(s.exact for s in doc.spans()), "code points of the text map every fragment exactly"
    assert {s.layer for s in tokens} <= set(doc.layer_ids())

    inspected = client.analysis.InspectDocumentGraph(
        typed.InspectDocumentGraphRequest(doc_id="py-doc", graph=doc.graph, offsets=CODE_POINT), timeout=60
    )
    assert inspected.raw_text == text and len(inspected.layers) == len(doc.layers)
    refused(lambda: client.analyze(text, steps=["no-such:step"]), grpc.StatusCode.INVALID_ARGUMENT)
    one_step = client.analyze(text, steps="turbo-sentdetect:rules")
    assert [s.text for s in one_step.sentences()] == [s.text for s in sentences], "one step as a str"

    failure = analysis.AnalysisStepFailure(
        step_id="turbo:example", failure=analysis.AnalyzeFailure(turbo_code=771, field=2, message="too long")
    )
    err = StepFailed([failure])
    assert (err.turbo_code, err.field, err.failures) == (771, 2, [failure]) and "turbo:example" in str(err)


def check_tls(port: str, certs: pathlib.Path) -> None:
    ca = (certs / "ca.pem").read_bytes()
    identity = {
        "certificate_chain": (certs / "client.pem").read_bytes(),
        "private_key": (certs / "client.key").read_bytes(),
    }
    with Client(f"https://localhost:{port}", tls=Tls(root_certificates=ca, **identity), token="sent-over-tls") as c:
        assert len(c.embed(EMBED, TEXTS)) == len(TEXTS)
    with Client(f"127.0.0.1:{port}", tls=Tls(root_certificates=ca, server_name="localhost", **identity)) as c:
        assert c.ready(EMBED, timeout=30)
    with Client(f"https://localhost:{port}", tls=Tls(root_certificates=ca), timeout=10) as no_identity:
        refused(lambda: no_identity.embed(EMBED, TEXTS), grpc.StatusCode.UNAVAILABLE)
    named = Tls(root_certificates=ca, server_name="other.example", **identity)
    with Client(f"localhost:{port}", tls=named, timeout=10) as wrong_name:
        refused(lambda: wrong_name.ready(), grpc.StatusCode.UNAVAILABLE)


def check_readme(addr: str, token: str) -> None:
    """The README's first example, run as written but for the address, the
    token and the served model names."""
    readme = (pathlib.Path(__file__).resolve().parent / "README.md").read_text(encoding="utf-8")
    block = readme.split("```python\n", 1)[1].split("```", 1)[0]
    for old, new in [
        ('Client("localhost:8081")', f"Client({addr!r}, token={token!r})"),
        ('"all-minilm-l6-v2"', repr(EMBED)),
        ('"bge-reranker-base"', repr(RERANK)),
    ]:
        assert old in block, f"the README example no longer has {old}"
        block = block.replace(old, new)
    printed = []
    exec(compile(block, "README.md", "exec"), {"print": lambda *a: printed.append(a)})
    assert len(printed) >= 3, printed


def main(argv: list[str]) -> None:
    if not __debug__:
        raise SystemExit("these checks are assertions; run without -O")
    if len(argv) != 5:
        raise SystemExit(__doc__)
    addr, token, tls_port, certs = argv[1], argv[2], argv[3], pathlib.Path(argv[4])
    check_installed_wheel()
    check_local_refusals()
    check_malformed_responses()
    check_result_types()
    check_batch_refresh()
    check_rerank_invariants()
    check_document_invariants()
    check_tokens(addr, token)
    with Client(addr, token=token, timeout=60) as client:
        check_embed(client)
        check_batches(client)
        check_rerank(client)
        check_analyze(client)
    check_deadlines(addr, token)
    check_readme(addr, token)
    check_tls(tls_port, certs)
    print(f"python client library ok: turboembed {turboembed.__version__} on Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main(sys.argv)
