"""The Client: typed calls over the turbo-kserve gRPC API."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import grpc
from turboembed_proto import (
    open_inference_grpc_pb2 as kserve,
    open_inference_grpc_pb2_grpc as kserve_grpc,
    turbo_analysis_pb2 as analysis,
    turbo_analysis_pb2_grpc as analysis_grpc,
    turbo_rerank_highlight_pb2 as rerank_pb,
)

from . import _answers as answers
from . import _args as args
from ._channel import (
    DEFAULT_MAX_MESSAGE_BYTES,
    PRIORITY_HEADER,
    Tls,
    check_call_timeout,
    check_priority,
    check_token_transport,
    open_channel,
    parse_target,
)
from ._errors import StepFailed, TurboError, from_rpc
from .results import Document, Embeddings, Reranked

CODE_POINT = answers.CODE_POINT
# TURBO_E_CAPACITY: the server's answer to a batch over the model's limit.
CAPACITY = 771


def _param(request, name: str, **value) -> None:
    request.parameters[name].CopyFrom(kserve.InferParameter(**value))


class Client:
    """A connection to one turbo-kserve.

    ``target`` is ``host:port`` (plaintext), ``http://host:port`` or
    ``https://host:port``; ``tls`` turns on TLS, and mutual TLS with a
    client identity. ``token`` is sent as ``authorization: Bearer``, and
    only over TLS or to a loopback address. ``priority`` is the device
    lane every call asks for (``interactive`` or ``bulk``), and ``timeout``
    the deadline in seconds of every call that sets none. A per-call
    timeout of 0, infinity or NaN is refused: gRPC does not expire 0 and
    ends the others at once. A negative per-call timeout is already spent
    and ends with ``DEADLINE_EXCEEDED``. Every
    call made through the client, raw stubs included, carries these.

    A refused call raises :class:`TurboError` from the typed methods; the
    raw stubs raise ``grpc.RpcError`` as generated stubs do. A bad
    argument raises ``ValueError`` or ``TypeError`` before anything is
    sent, as does any call on a closed client.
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
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or not timeout > 0
        ):
            raise ValueError(f"timeout must be a positive finite number of seconds, not {timeout!r}")
        args.positive(max_message_bytes, "max_message_bytes", 2**31 - 1)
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

    def _check_open(self) -> None:
        if self._defaults.closed:
            raise ValueError("client is closed")

    def _call(self, method, request, timeout, metadata=None):
        check_call_timeout(timeout)
        try:
            return method(request, timeout=timeout, metadata=metadata)
        except grpc.RpcError as err:
            raise from_rpc(err) from err

    # ---- Server and models ------------------------------------------------

    def capabilities(self, *, timeout: float | None = None) -> analysis.CapabilitiesResponse:
        """The served bundles, profiles and limits (``CapabilitiesResponse``)."""
        return self._call(self.analysis.Capabilities, analysis.CapabilitiesRequest(), timeout)

    def ready(self, model: str | None = None, *, timeout: float | None = None) -> bool:
        """Whether the server, or the named model, is ready for calls."""
        if model is None:
            return self._call(self.inference.ServerReady, kserve.ServerReadyRequest(), timeout).ready
        args.name(model, "model")
        return self._call(self.inference.ModelReady, kserve.ModelReadyRequest(name=model), timeout).ready

    def model_info(self, model: str, *, timeout: float | None = None) -> dict[str, str]:
        """The model's ``ModelMetadata`` properties (``model_info.dim``,
        ``model_info.max_batch``, ``model_info.task`` and the rest)."""
        args.name(model, "model")
        meta = self._call(self.inference.ModelMetadata, kserve.ModelMetadataRequest(name=model), timeout)
        return dict(meta.properties)

    def _batch_limit(self, model: str, timeout: float | None, *, fresh: bool = False) -> int:
        """The model's ``max_batch``, read once per client and again when
        ``fresh``. A model that declares none is refused rather than sent
        every text in one call: ``batch_size`` then says how many."""
        if fresh or model not in self._max_batch:
            raw = self.model_info(model, timeout=timeout).get("model_info.max_batch", "")
            if not raw.isdigit() or int(raw) == 0:
                raise TurboError(
                    f"model {model!r} declares no model_info.max_batch ({raw!r}); pass batch_size",
                )
            self._max_batch[model] = int(raw)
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
        A whole-number argument is 1 or more; leave it out for the default.
        More texts than the model's batch limit go as several calls of at
        most ``batch_size`` (the model's ``max_batch`` when not given), and
        the vectors come back in the texts' order. ``priority`` overrides
        the client's lane for this call, ``bulk`` for indexing.
        """
        self._check_open()
        check_call_timeout(timeout)
        args.name(model, "model")
        rows = args.texts(texts, "texts")
        template = kserve.ModelInferRequest(model_name=model)
        if role is not None:
            _param(template, "prompt_role", string_param=args.choice(args.ROLES, role, "role"))
        if normalize is not None:
            _param(template, "normalize", string_param=args.choice(args.NORMALIZE, normalize, "normalize"))
        if truncate is not None:
            _param(template, "truncate", string_param=args.choice(args.TRUNCATE, truncate, "truncate"))
        if max_tokens is not None:
            _param(template, "max_tokens", int64_param=args.positive(max_tokens, "max_tokens"))
        if dim is not None:
            _param(template, "output_dim", int64_param=args.positive(dim, "dim"))
        metadata = None if priority is None else [(PRIORITY_HEADER, check_priority(priority))]
        if batch_size is not None:
            args.positive(batch_size, "batch_size")
        if not rows:
            return Embeddings(model, 0, b"", 0, 0)
        if batch_size is not None:
            return self._embed_batches(template, rows, batch_size, metadata, timeout)
        step = self._batch_limit(model, timeout) if len(rows) > 1 else 1
        try:
            return self._embed_batches(template, rows, step, metadata, timeout)
        except TurboError as err:
            # The model may have been reloaded with a smaller batch limit
            # than the one this client read: read it again, and retry once
            # if it shrank.
            if err.turbo_code != CAPACITY or step == 1:
                raise
            smaller = self._batch_limit(model, timeout, fresh=True)
            if smaller >= step:
                raise
            return self._embed_batches(template, rows, smaller, metadata, timeout)

    def _embed_batches(self, template, rows: list[str], step: int, metadata, timeout) -> Embeddings:
        parts, width, tokens, cut = [], None, 0, 0
        for at in range(0, len(rows), step):
            request = kserve.ModelInferRequest()
            request.CopyFrom(template)
            batch = rows[at : at + step]
            tensor = request.inputs.add(name="texts", datatype="BYTES", shape=[len(batch)])
            tensor.contents.bytes_contents.extend(t.encode("utf-8") for t in batch)
            response = self._call(self.inference.ModelInfer, request, timeout, metadata)
            raw, d = answers.vectors(response, len(batch))
            if width is not None and d != width:
                raise TurboError(f"batches answered vectors of {width} and {d} values")
            width = d
            parts.append(raw)
            tokens += answers.int_parameter(response.parameters, "input_tokens")
            cut += answers.int_parameter(response.parameters, "truncated_rows")
        return Embeddings(template.model_name, width or 0, b"".join(parts), tokens, cut)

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
        """Every passage once, ordered by relevance to ``query``, best first,
        through ``RerankAndHighlight`` with the cross-encoder ``model``.

        ``highlights`` asks for the spans of the ``top_k`` best passages
        (10 when not given) that answer the query (``True`` lets the
        server pick the method; or ``subword_maxsim``, ``range_pool`` with
        ``embed_model``, or ``extractive_qa`` with ``qa_model``), at most
        ``max_snippets`` each (2 when not given). Highlight offsets are
        code points of the passage. A whole-number argument is 1 or more;
        leave it out for the default.
        """
        self._check_open()
        args.name(query, "query")
        args.name(model, "model")
        mode = args.highlight_mode(highlights)
        texts = args.texts(passages, "passages")
        ids = [""] * len(texts) if doc_ids is None else args.texts(doc_ids, "doc_ids")
        if len(ids) != len(texts):
            raise ValueError(f"{len(ids)} doc_ids for {len(texts)} passages")
        request = rerank_pb.RerankAndHighlightRequest(
            query=query,
            rerank_model=model,
            embed_model=args.optional_name(embed_model, "embed_model"),
            qa_model=args.optional_name(qa_model, "qa_model"),
            offsets=CODE_POINT,
            highlight_mode=mode,
            highlight_top_k=args.optional_positive(top_k, "top_k"),
            max_snippets_per_candidate=args.optional_positive(max_snippets, "max_snippets"),
            query_tokens=args.optional_positive(query_tokens, "query_tokens"),
            max_tokens=args.optional_positive(max_tokens, "max_tokens"),
        )
        for doc_id, text in zip(ids, texts, strict=True):
            request.candidates.add(doc_id=doc_id, text=text)
        response = self._call(self.analysis.RerankAndHighlight, request, timeout)
        return answers.reranked(response, texts, ids)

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
        ``model`` is the served model the embedding steps use. A failed
        step raises :class:`StepFailed`, which keeps the document the
        other steps finished as its ``document``.
        """
        self._check_open()
        check_call_timeout(timeout)
        args.name(text, "text")
        args.name(doc_id, "doc_id")
        request = analysis.AnalyzePipelineRequest(
            doc_id=doc_id,
            text=text,
            offsets=CODE_POINT,
            profile=args.optional_name(profile, "profile"),
            steps=[] if steps is None else args.texts(steps, "steps"),
            model=args.optional_name(model, "model"),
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
        doc = None
        if complete is not None and complete.HasField("typed"):
            doc = answers.document(complete, receipt)
        if failures:
            raise StepFailed(failures, doc if receipt is not None else None)
        if doc is None:
            raise TurboError("the analysis stream ended without its document")
        if receipt is None:
            raise TurboError("the analysis stream ended without its receipt; the document is incomplete")
        return doc
