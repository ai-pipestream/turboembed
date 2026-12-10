"""What the wrapper's calls answer: plain Python values over the proto
messages, which each keeps for anything the wrapper does not lift."""

from __future__ import annotations

import operator
import sys
from array import array
from dataclasses import dataclass, field
from typing import Iterator, Sequence

from turboembed_proto import turbo_typed_annotations_pb2 as typed


class Embeddings(Sequence[list[float]]):
    """One vector per text, in the order the texts were given.

    ``raw`` is the vectors as the server sent them: little-endian float32,
    row-major, ``len(self) * dim`` values, ready for
    ``numpy.frombuffer(raw, "<f4").reshape(-1, dim)``. Indexing and
    iterating give each row as a list of Python floats. No texts answer
    no rows, ``dim`` 0 and ``raw`` empty, without a call.
    """

    def __init__(self, model: str, dim: int, raw: bytes, input_tokens: int, truncated_rows: int) -> None:
        if dim < 0 or (dim == 0 and raw) or (dim and len(raw) % (4 * dim)):
            raise ValueError(f"{len(raw)} vector bytes are not rows of {dim} float32 values")
        self.model = model
        self.dim = dim
        self.raw = raw
        self.input_tokens = input_tokens
        self.truncated_rows = truncated_rows
        values = array("f")
        values.frombytes(raw)
        if sys.byteorder == "big":
            values.byteswap()
        self._values = values

    def __len__(self) -> int:
        return len(self._values) // self.dim if self.dim else 0

    def __getitem__(self, i):  # type: ignore[override]
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if isinstance(i, bool):
            raise TypeError("vector indices must be integers or slices, not bool")
        try:
            i = operator.index(i)
        except TypeError:
            raise TypeError(f"vector indices must be integers or slices, not {type(i).__name__}") from None
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("vector index out of range")
        return self._values[i * self.dim : (i + 1) * self.dim].tolist()

    def __iter__(self) -> Iterator[list[float]]:
        return (self[i] for i in range(len(self)))

    @property
    def vectors(self) -> list[list[float]]:
        return list(self)

    def __repr__(self) -> str:
        return f"Embeddings(model={self.model!r}, rows={len(self)}, dim={self.dim})"


@dataclass(frozen=True)
class Highlight:
    """A passage span that answers the query, in code points of the
    passage, so ``passage[start:end] == text``."""

    start: int
    end: int
    score: float
    text: str
    parent_start: int
    parent_end: int


@dataclass(frozen=True)
class Reranked:
    """One passage's place in the ranking, best first.

    ``index`` is its position in the passages given, ``logit`` the
    cross-encoder's raw score and ``probability`` its calibrated relevance
    (the logistic of the logit when the model carries no calibration).
    """

    index: int
    doc_id: str
    text: str
    logit: float
    probability: float
    p_value: float | None
    highlights: list[Highlight] = field(default_factory=list)
    qa_abstained: bool = False
    qa_null_probability: float | None = None


@dataclass(frozen=True)
class Span:
    """One annotation of a layer and the text it covers.

    ``start`` and ``end`` are code points of the document's text, so
    ``document.text[start:end] == text``; an annotation of several
    fragments covers its first to its last, each in ``fragments``.
    ``kind`` names the annotation's value (``sentence``, ``token``,
    ``entity``...), and ``annotation`` is the proto ``TypedAnnotation``.
    ``exact`` is whether every fragment maps exactly onto the text
    (``SPAN_OUTCOME_EXACT``); a widened or deleted fragment, which the
    annotation's ``spans`` keep with its outcome, makes it ``False``.
    """

    layer: str
    kind: str | None
    start: int
    end: int
    text: str
    fragments: tuple[tuple[int, int], ...]
    annotation: typed.TypedAnnotation
    exact: bool = True


class Document:
    """The typed result of one analyzed document (``TypedDocumentResult``).

    Spans are in code points of ``text``, the unit a Python ``str``
    indexes. ``graph`` is the DocumentGraph bytes the server answered,
    for ``InspectDocumentGraph`` and other calls that take one; ``proto``
    is the whole typed result and ``receipt`` the stream's
    ``ProcessingReceipt``. Where a release policy withheld the text,
    ``text`` is empty and the spans' ``text`` with it.
    """

    def __init__(self, result: typed.TypedDocumentResult, graph: bytes, receipt: typed.ProcessingReceipt) -> None:
        self.proto = result
        self.graph = graph
        self.receipt = receipt

    @property
    def doc_id(self) -> str:
        return self.proto.doc_id

    @property
    def text(self) -> str:
        return self.proto.raw_text

    @property
    def layers(self) -> list:
        return list(self.proto.layers)

    def layer_ids(self) -> list[str]:
        return [layer.id for layer in self.proto.layers]

    def spans(self, layer: str | None = None, kind: str | None = None) -> list[Span]:
        """Every spanned annotation, of one layer id and one value kind
        when given, in layer then annotation order."""
        text = self.proto.raw_text
        out = []
        for lay in self.proto.layers:
            if layer is not None and lay.id != layer:
                continue
            for ann in lay.annotations:
                value = ann.WhichOneof("value")
                if not ann.spans or (kind is not None and value != kind):
                    continue
                frags = tuple((s.start, s.end) for s in ann.spans)
                start, end = frags[0][0], frags[-1][1]
                exact = all(s.outcome == typed.SPAN_OUTCOME_EXACT for s in ann.spans)
                out.append(Span(lay.id, value, start, end, text[start:end], frags, ann, exact))
        return out

    def sentences(self) -> list[Span]:
        return self.spans(kind="sentence")

    def tokens(self) -> list[Span]:
        return self.spans(kind="token")

    def entities(self) -> list[Span]:
        return self.spans(kind="entity")

    def __repr__(self) -> str:
        return f"Document(doc_id={self.doc_id!r}, chars={len(self.text)}, layers={self.layer_ids()})"
