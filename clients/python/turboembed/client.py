"""The Client: typed calls over the turbo-kserve gRPC API."""

from __future__ import annotations

import collections.abc
import math
from typing import Iterable, Sequence

import grpc
from turboembed_proto import (
    open_inference_grpc_pb2 as kserve,
    open_inference_grpc_pb2_grpc as kserve_grpc,
    turbo_analysis_pb2 as analysis,
    turbo_analysis_pb2_grpc as analysis_grpc,
    turbo_rerank_highlight_pb2 as rerank_pb,
    turbo_typed_annotations_pb2 as typed,
)

from ._channel import (
    DEFAULT_MAX_MESSAGE_BYTES,
    PRIORITY_HEADER,
    Tls,
    check_priority,
    check_token_transport,
    open_channel,
    parse_target,
)
from ._errors import StepFailed, TurboError, from_rpc
from .results import Document, Embeddings, Highlight, Reranked

CODE_POINT = typed.OFFSET_MODE_CODE_POINT

_ROLES = {"query": "PROMPT_QUERY", "document": "PROMPT_DOCUMENT", "none": "PROMPT_NONE"}
_NORMALIZE = {"model": "NORMALIZE_MODEL", "none": "NORMALIZE_NONE", "l2": "NORMALIZE_L2"}
_TRUNCATE = {"model": "TRUNCATE_MODEL", "none": "TRUNCATE_NONE", "right": "TRUNCATE_RIGHT", "left": "TRUNCATE_LEFT"}
_HIGHLIGHTS = {
    False: rerank_pb.RERANK_HIGHLIGHT_MODE_NONE,
    True: rerank_pb.RERANK_HIGHLIGHT_MODE_AUTO,
    "auto": rerank_pb.RERANK_HIGHLIGHT_MODE_AUTO,
    "subword_maxsim": rerank_pb.RERANK_HIGHLIGHT_MODE_SUBWORD_MAXSIM,
    "range_pool": rerank_pb.RERANK_HIGHLIGHT_MODE_RANGE_POOL,
    "extractive_qa": rerank_pb.RERANK_HIGHLIGHT_MODE_EXTRACTIVE_QA,
}


def _choice(table: dict, value, what: str):
    try:
        return table[value]
    except (KeyError, TypeError):
        names = ", ".join(repr(k) for k in table)
        raise ValueError(f"{what} must be one of {names}, not {value!r}") from None


def _count(value, what: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (maximum is not None and value > maximum):
        bound = f"0..{maximum}" if maximum is not None else "0 or more"
        raise ValueError(f"{what} must be a whole number of {bound}, not {value!r}")
    return value


def _texts(texts, what: str) -> list[str]:
    if isinstance(texts, str):
        return [texts]
    if isinstance(texts, collections.abc.Mapping):
        raise TypeError(f"{what} must be a str or an iterable of str, not a mapping")
    try:
        out = list(texts)
    except TypeError:
        raise TypeError(f"{what} must be a str or an iterable of str, not {type(texts).__name__}") from None
    for t in out:
        if not isinstance(t, str):
            raise TypeError(f"each of {what} must be a str, not {type(t).__name__}")
    return out


def _name(value, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _int_parameter(parameters, name: str) -> int:
    """One integer response parameter. Absent is 0; present in any other
    oneof arm is a server answer this client cannot read, refused instead
    of silently counted as 0."""
    if name not in parameters:
        return 0
    param = parameters[name]
    try:
        arm = param.WhichOneof("parameter_choice")
    except ValueError as err:
        raise TurboError(f"parameter {name!r} has no readable value") from err
    if arm != "int64_param":
        raise TurboError(f"parameter {name!r} came back as {arm!r}, not an integer")
    return param.int64_param


def _param(request, name: str, **value) -> None:
    request.parameters[name].CopyFrom(kserve.InferParameter(**value))


class Client:
    """A connection to one turbo-kserve.

    ``target`` is ``host:port`` (plaintext), ``http://host:port`` or
    ``https://host:port``; ``tls`` turns on TLS, and mutual TLS with a
    client identity. ``token`` is sent as ``authorization: Bearer``, and
    only over TLS or to a loopback address. ``priority`` is the device
    lane every call asks for (``interactive`` or ``bulk``), and ``timeout``
    the deadline in seconds of every call that sets none. Every call made
    through the client, raw stubs included, carries these.

    A refused call raises :class:`TurboError` from the typed methods; the
    raw stubs raise ``grpc.RpcError`` as generated stubs do.
    """

    def __init__(
        self,
        target: str,
        *,
        token: str | None = None,
        tls: Tls | None = None,
        priority: str = "interactive",
        timeout: float | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        options: Sequence[tuple[str, object]] = (),
    ) -> None:
        parsed = parse_target(target, tls)
        check_token_transport(parsed, token)
        check_priority(priority)
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not timeout > 0
        ):
            raise ValueError(f"timeout must be a positive finite number of seconds, not {timeout!r}")
        if _count(max_message_bytes, "max_message_bytes") == 0:
            raise ValueError("max_message_bytes must be at least 1")
        self.target = parsed.address
        self._raw, self._channel, self._defaults = open_channel(
            parsed, tls, token, priority, timeout, max_message_bytes, list(options)
        )
        self.analysis = analysis_grpc.AnalysisServiceStub(self._channel)
        self.inference = kserve_grpc.GRPCInferenceServiceStub(self._channel)
        self._max_batch: dict[str, int] = {}

    @property
    def channel(self) -> grpc.Channel:
        """The channel with the client's token, lane and deadline on every call."""
        return self._channel

    def stub(self, stub_class):
        """A generated stub of any service on this client's channel, such as
        ``client.stub(turbo_vocabulary_pb2_grpc.TurboVocabularyServiceStub)``."""
        return stub_class(self._channel)

    def close(self) -> None:
        self._defaults.close()
        self._raw.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _call(self, method, request, timeout, metadata=None):
        try:
            return method(request, timeout=timeout, metadata=metadata)
        except grpc.RpcError as err:
            raise from_rpc(err) from err

    # ---- Server and models ------------------------------------------------

    def capabilities(self, *, timeout: float | None = None):
        """The served bundles, profiles and limits (``CapabilitiesResponse``)."""
        return self._call(self.analysis.Capabilities, analysis.CapabilitiesRequest(), timeout)

    def ready(self, model: str | None = None, *, timeout: float | None = None) -> bool:
        """Whether the server, or the named model, is ready for calls."""
        if model is None:
            return self._call(self.inference.ServerReady, kserve.ServerReadyRequest(), timeout).ready
        return self._call(self.inference.ModelReady, kserve.ModelReadyRequest(name=model), timeout).ready

    def model_info(self, model: str, *, timeout: float | None = None) -> dict[str, str]:
        """The model's ``ModelMetadata`` properties (``model_info.dim``,
        ``model_info.max_batch``, ``model_info.task`` and the rest)."""
        meta = self._call(self.inference.ModelMetadata, kserve.ModelMetadataRequest(name=model), timeout)
        return dict(meta.properties)

    def _batch_limit(self, model: str, timeout: float | None) -> int:
        if model not in self._max_batch:
            raw = self.model_info(model, timeout=timeout).get("model_info.max_batch", "0")
            self._max_batch[model] = int(raw) if raw.isdigit() else 0
        return self._max_batch[model]

    # ---- Embeddings ---------------------------------------------------------

    def embed(
        self,
        model: str,
        texts: str | Iterable[str],
        *,
        role: str | None = None,
        dim: int | None = None,
        normalize: str | None = None,
        truncate: str | None = None,
        max_tokens: int | None = None,
        batch_size: int | None = None,
        priority: str | None = None,
        timeout: float | None = None,
    ) -> Embeddings:
        """One vector per text through ``ModelInfer``.

        ``role`` (``query``, ``document`` or ``none``) prepends the
        bundle's prefix; ``dim`` keeps the first ``dim`` values, one of
        the widths the model declares; ``normalize`` (``model``, ``none``,
        ``l2``), ``truncate`` (``model``, ``none``, ``right``, ``left``) and
        ``max_tokens`` are the request's own (docs/kserve.md, Parameters).
        More texts than the model's batch limit go as several calls of at
        most ``batch_size`` (the model's ``max_batch`` when not given), and
        the vectors come back in the texts' order. ``priority`` overrides
        the client's lane for this call, ``bulk`` for indexing.
        """
        _name(model, "model")
        rows = _texts(texts, "texts")
        template = kserve.ModelInferRequest(model_name=model)
        if role is not None:
            _param(template, "prompt_role", string_param=_choice(_ROLES, role, "role"))
        if normalize is not None:
            _param(template, "normalize", string_param=_choice(_NORMALIZE, normalize, "normalize"))
        if truncate is not None:
            _param(template, "truncate", string_param=_choice(_TRUNCATE, truncate, "truncate"))
        if max_tokens is not None:
            _param(template, "max_tokens", int64_param=_count(max_tokens, "max_tokens", 4294967295))
        if dim is not None:
            _param(template, "output_dim", int64_param=_count(dim, "dim"))
        metadata = None if priority is None else [(PRIORITY_HEADER, check_priority(priority))]
        if batch_size is not None and _count(batch_size, "batch_size") == 0:
            raise ValueError("batch_size must be at least 1")
        if not rows:
            return Embeddings(model, 0, b"", 0, 0)
        if batch_size is None:
            step = self._batch_limit(model, timeout) if len(rows) > 1 else 1
        else:
            step = batch_size
        step = step or len(rows)
        parts, width, tokens, cut = [], None, 0, 0
        for at in range(0, len(rows), step):
            request = kserve.ModelInferRequest()
            request.CopyFrom(template)
            batch = rows[at : at + step]
            tensor = request.inputs.add(name="texts", datatype="BYTES", shape=[len(batch)])
            tensor.contents.bytes_contents.extend(t.encode("utf-8") for t in batch)
            response = self._call(self.inference.ModelInfer, request, timeout, metadata)
            raw, d = _vectors(response, len(batch))
            if width is not None and d != width:
                raise TurboError(f"batches answered vectors of {width} and {d} values")
            width = d
            parts.append(raw)
            tokens += _int_parameter(response.parameters, "input_tokens")
            cut += _int_parameter(response.parameters, "truncated_rows")
        return Embeddings(model, width or 0, b"".join(parts), tokens, cut)

    # ---- Reranking ----------------------------------------------------------

    def rerank(
        self,
        query: str,
        passages: Iterable[str],
        *,
        model: str,
        doc_ids: Iterable[str] | None = None,
        highlights: bool | str = False,
        embed_model: str | None = None,
        qa_model: str | None = None,
        top_k: int | None = None,
        max_snippets: int | None = None,
        query_tokens: int | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> list[Reranked]:
        """The passages ordered by relevance to ``query``, best first, through
        ``RerankAndHighlight`` with the cross-encoder ``model``.

        ``highlights`` asks for the spans of the ``top_k`` best passages
        that answer the query (``True`` lets the server pick the method;
        or ``subword_maxsim``, ``range_pool`` with ``embed_model``, or
        ``extractive_qa`` with ``qa_model``). Highlight offsets are code
        points of the passage.
        """
        _name(query, "query")
        _name(model, "model")
        if highlights is not False and highlights is not True and not isinstance(highlights, str):
            raise ValueError(
                f"highlights must be a bool or one of {', '.join(repr(k) for k in _HIGHLIGHTS if isinstance(k, str))}, not {highlights!r}"
            )
        texts = _texts(passages, "passages")
        ids = [""] * len(texts) if doc_ids is None else _texts(doc_ids, "doc_ids")
        if len(ids) != len(texts):
            raise ValueError(f"{len(ids)} doc_ids for {len(texts)} passages")
        request = rerank_pb.RerankAndHighlightRequest(
            query=query,
            rerank_model=model,
            embed_model=embed_model or "",
            qa_model=qa_model or "",
            offsets=CODE_POINT,
            highlight_mode=_choice(_HIGHLIGHTS, highlights, "highlights"),
            highlight_top_k=_count(top_k or 0, "top_k", 4294967295),
            max_snippets_per_candidate=_count(max_snippets or 0, "max_snippets", 4294967295),
            query_tokens=_count(query_tokens or 0, "query_tokens", 4294967295),
            max_tokens=_count(max_tokens or 0, "max_tokens", 4294967295),
        )
        for doc_id, text in zip(ids, texts, strict=True):
            request.candidates.add(doc_id=doc_id, text=text)
        response = self._call(self.analysis.RerankAndHighlight, request, timeout)
        if response.offsets != CODE_POINT:
            raise TurboError(
                f"the server answered highlight offsets in mode {response.offsets}, not code points; "
                "refusing to reinterpret them"
            )
        out = []
        for r in response.results:
            if r.input_index >= len(texts):
                raise TurboError(f"the server ranked passage {r.input_index} of {len(texts)}")
            spans = [
                Highlight(h.span_start, h.span_end, h.score, h.surface, h.parent_span_start, h.parent_span_end)
                for h in r.highlights
            ]
            out.append(
                Reranked(
                    index=r.input_index,
                    doc_id=r.doc_id,
                    text=texts[r.input_index],
                    logit=r.raw_logit,
                    probability=r.calibrated_probability,
                    p_value=r.conformal_p_value if r.HasField("conformal_p_value") else None,
                    highlights=spans,
                    qa_abstained=r.qa_abstained,
                    qa_null_probability=r.qa_null_probability if r.HasField("qa_null_probability") else None,
                )
            )
        return out

    # ---- Document analysis --------------------------------------------------

    def analyze(
        self,
        text: str,
        *,
        profile: str | None = None,
        steps: str | Sequence[str] | None = None,
        model: str | None = None,
        doc_id: str = "",
        timeout: float | None = None,
    ) -> Document:
        """One document through ``AnalyzeDocumentProgressive``, answered as
        its typed layers in code points of ``text``.

        ``profile`` names a pipeline (``default-v1``, ``retrieval-v1``...,
        the server's ``default`` when neither it nor ``steps`` is given);
        ``steps`` lists step ids instead (one id may be given as a str).
        ``model`` is the served model the
        embedding steps use. A failed step raises :class:`StepFailed`.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, not {type(text).__name__}")
        request = analysis.AnalyzePipelineRequest(
            doc_id=doc_id,
            text=text,
            offsets=CODE_POINT,
            profile=profile or "",
            steps=[steps] if isinstance(steps, str) else list(steps or ()),
            model=model or "",
            typed_result=analysis.TypedResultOptions(offsets=CODE_POINT),
        )
        complete, receipt, failures = None, None, []
        try:
            for event in self.analysis.AnalyzeDocumentProgressive(request, timeout=timeout):
                kind = event.WhichOneof("event")
                if kind == "step_failed":
                    failures.append(event.step_failed)
                elif kind == "complete":
                    complete = event.complete
                elif kind == "receipt":
                    receipt = event.receipt
        except grpc.RpcError as err:
            raise from_rpc(err) from err
        if failures:
            raise StepFailed(failures)
        if complete is None or not complete.HasField("typed"):
            raise TurboError("the analysis stream ended without its document")
        if receipt is None:
            raise TurboError("the analysis stream ended without its receipt; the document is incomplete")
        if complete.typed.offsets != CODE_POINT:
            raise TurboError(
                f"the server answered typed offsets in mode {complete.typed.offsets}, not code points; "
                "refusing to reinterpret them"
            )
        return Document(complete.typed, complete.graph, receipt)


def _vectors(response, rows: int) -> tuple[bytes, int]:
    """The float32 rows of a ModelInfer answer, checked against its shape."""
    if len(response.outputs) != 1 or len(response.raw_output_contents) != 1:
        raise TurboError(f"expected one output tensor, got {len(response.outputs)}")
    out = response.outputs[0]
    if out.datatype != "FP32" or len(out.shape) != 2 or out.shape[0] != rows:
        raise TurboError(f"expected FP32 [{rows}, dim] vectors, got {out.datatype} {list(out.shape)}")
    dim = out.shape[1]
    raw = response.raw_output_contents[0]
    if dim <= 0 or len(raw) != rows * dim * 4:
        raise TurboError(f"{len(raw)} vector bytes for {rows} rows of {dim} values")
    return raw, dim
