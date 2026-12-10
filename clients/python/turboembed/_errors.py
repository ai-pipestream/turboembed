"""The one error type the wrapper raises for a refused or failed call."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import grpc

if TYPE_CHECKING:
    from turboembed_proto.turbo_analysis_pb2 import AnalysisStepFailure

    from .results import Document


class TurboError(Exception):
    """A call the server refused, an answer this client could not read,
    or a call that failed on the way.

    ``code`` is the gRPC status (``None`` for a pipeline step that failed
    inside a stream that itself succeeded, and for an unreadable answer).
    ``turbo_code`` and ``field`` are the server's ``turbo-code`` and
    ``turbo-field`` trailers, the ``TURBO_E_*`` status in decimal and the
    request field number it names; each is ``None`` where the server named
    none, never 0 (docs/kserve.md, Errors).
    """

    def __init__(
        self,
        message: str,
        *,
        code: grpc.StatusCode | None = None,
        turbo_code: int | None = None,
        field: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = message
        self.turbo_code = turbo_code or None
        self.field = field or None


class StepFailed(TurboError):
    """Steps of an analysis pipeline failed (``AnalysisStepFailure``).

    ``failures`` holds every failed step, the first of which names the
    error's ``turbo_code`` and ``field``. ``document`` is what the other
    steps finished, with its receipt, or ``None`` when the stream ended
    without one.
    """

    def __init__(self, failures: Sequence[AnalysisStepFailure], document: Document | None = None) -> None:
        failures = list(failures)
        if not failures:
            raise ValueError("StepFailed needs at least one failed step")
        first = failures[0]
        names = ", ".join(f.step_id for f in failures)
        super().__init__(
            f"analysis steps failed: {names}: {first.failure.message}",
            turbo_code=first.failure.turbo_code,
            field=first.failure.field,
        )
        self.failures = failures
        self.document = document


def _trailer(err: grpc.RpcError, key: str) -> int | None:
    trailing = getattr(err, "trailing_metadata", None)
    for k, v in (trailing() if callable(trailing) else None) or ():
        if k == key:
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
    return None


def from_rpc(err: grpc.RpcError) -> TurboError:
    """The :class:`TurboError` for a failed call, keeping its trailers."""
    code = err.code() if callable(getattr(err, "code", None)) else None
    details = err.details() if callable(getattr(err, "details", None)) else str(err)
    out = TurboError(
        details or (code.name if code else "call failed"),
        code=code,
        turbo_code=_trailer(err, "turbo-code"),
        field=_trailer(err, "turbo-field"),
    )
    out.__cause__ = err
    return out
