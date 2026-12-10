"""The one error type the wrapper raises for a refused or failed call."""

from __future__ import annotations

import grpc


class TurboError(Exception):
    """A call the server refused or that failed on the way.

    ``code`` is the gRPC status (``None`` for a pipeline step that failed
    inside a stream that itself succeeded). ``turbo_code`` and ``field``
    are the server's ``turbo-code`` and ``turbo-field`` trailers, the
    ``TURBO_E_*`` status in decimal and the request field it names, or
    ``None`` where the server sent none (docs/kserve.md, Errors).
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
        self.turbo_code = turbo_code
        self.field = field


class StepFailed(TurboError):
    """A step of an analysis pipeline failed (``AnalysisStepFailure``)."""

    def __init__(self, failures: list) -> None:
        first = failures[0]
        names = ", ".join(f.step_id for f in failures)
        super().__init__(
            f"analysis steps failed: {names}: {first.failure.message}",
            turbo_code=first.failure.turbo_code or None,
            field=first.failure.field or None,
        )
        self.failures = failures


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
