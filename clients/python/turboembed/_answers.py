"""Reading the server's answers. An answer this client cannot read as the
typed result it promises is refused with TurboError, never reinterpreted."""

from __future__ import annotations

from turboembed_proto import turbo_typed_annotations_pb2 as typed

from ._errors import TurboError
from .results import Document, Highlight, Reranked

CODE_POINT = typed.OFFSET_MODE_CODE_POINT
# The embedding model's one output (server/src/kserve/respond.rs). A tensor
# named anything else, including rerank `scores`, is not these vectors.
VECTORS = "vectors"


def vectors(response, rows: int) -> tuple[bytes, int]:
    """The float32 rows of a ModelInfer answer.

    The one output must be named ``vectors``, datatype ``FP32``, shape
    ``[rows, dim]`` with ``dim > 0``, and that many little-endian bytes.
    A ``scores`` tensor, including class logits of width 2, is refused.
    """
    if len(response.outputs) != 1 or len(response.raw_output_contents) != 1:
        raise TurboError(f"expected one output tensor, got {len(response.outputs)}")
    out = response.outputs[0]
    shape = list(out.shape)
    dim = shape[1] if len(shape) == 2 else -1
    if out.name != VECTORS or out.datatype != "FP32" or len(shape) != 2 or shape[0] != rows or dim <= 0:
        raise TurboError(
            f"expected FP32 vectors named {VECTORS!r} shaped [{rows}, dim] with dim > 0, "
            f"got {out.name!r} {out.datatype} {shape}"
        )
    raw = response.raw_output_contents[0]
    if len(raw) != rows * dim * 4:
        raise TurboError(f"{len(raw)} vector bytes for {rows} rows of {dim} values")
    return raw, dim


def int_parameter(parameters, name: str) -> int:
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


def reranked(response, texts: list[str], ids: list[str]) -> list[Reranked]:
    """The ranking: every passage exactly once, its doc_id echoed, and each
    highlight inside its passage, its surface the passage's own text there."""
    if response.offsets != CODE_POINT:
        raise TurboError(
            f"the server answered highlight offsets in mode {response.offsets}, not code points; "
            "refusing to reinterpret them"
        )
    if len(response.results) != len(texts):
        raise TurboError(f"the server ranked {len(response.results)} of {len(texts)} passages")
    seen: set[int] = set()
    out = []
    for r in response.results:
        i = r.input_index
        if i >= len(texts) or i in seen:
            raise TurboError(f"the server ranked passage {i} of {len(texts)} out of place or twice")
        seen.add(i)
        if r.doc_id != ids[i]:
            raise TurboError(f"passage {i} came back as doc_id {r.doc_id!r}, not {ids[i]!r}")
        passage = texts[i]
        spans = []
        for h in r.highlights:
            if not h.span_start < h.span_end <= len(passage):
                raise TurboError(f"highlight {h.span_start}..{h.span_end} is outside passage {i} ({len(passage)})")
            text = passage[h.span_start : h.span_end]
            if h.surface != text:
                raise TurboError(f"highlight {h.span_start}..{h.span_end} of passage {i} is not its surface")
            spans.append(Highlight(h.span_start, h.span_end, h.score, text, h.parent_span_start, h.parent_span_end))
        out.append(
            Reranked(
                index=i,
                doc_id=r.doc_id,
                text=passage,
                logit=r.raw_logit,
                probability=r.calibrated_probability,
                p_value=r.conformal_p_value if r.HasField("conformal_p_value") else None,
                highlights=spans,
                qa_abstained=r.qa_abstained,
                qa_null_probability=r.qa_null_probability if r.HasField("qa_null_probability") else None,
            )
        )
    return out


def document(complete, receipt) -> Document:
    """The typed document of a Complete event: in code points, every
    fragment inside the text (or the withheld text's length) with a
    served outcome."""
    result = complete.typed
    if result.offsets != CODE_POINT:
        raise TurboError(
            f"the server answered typed offsets in mode {result.offsets}, not code points; "
            "refusing to reinterpret them"
        )
    withheld = not result.raw_text and result.HasField("withheld_text_len")
    limit = result.withheld_text_len if withheld else len(result.raw_text)
    for layer in result.layers:
        for ann in layer.annotations:
            for s in ann.spans:
                if not s.start <= s.end <= limit:
                    raise TurboError(f"{layer.id}: span {s.start}..{s.end} is outside the text ({limit})")
                if s.outcome == typed.SPAN_OUTCOME_UNSPECIFIED:
                    raise TurboError(f"{layer.id}: span {s.start}..{s.end} has no outcome")
    return Document(result, complete.graph, receipt)
