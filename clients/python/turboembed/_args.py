"""Checks on the caller's arguments, made before anything is sent."""

from __future__ import annotations

import collections.abc

from turboembed_proto import turbo_rerank_highlight_pb2 as rerank_pb

UINT32_MAX = 4294967295

ROLES = {"query": "PROMPT_QUERY", "document": "PROMPT_DOCUMENT", "none": "PROMPT_NONE"}
NORMALIZE = {"model": "NORMALIZE_MODEL", "none": "NORMALIZE_NONE", "l2": "NORMALIZE_L2"}
TRUNCATE = {"model": "TRUNCATE_MODEL", "none": "TRUNCATE_NONE", "right": "TRUNCATE_RIGHT", "left": "TRUNCATE_LEFT"}
HIGHLIGHTS = {
    "auto": rerank_pb.RERANK_HIGHLIGHT_MODE_AUTO,
    "subword_maxsim": rerank_pb.RERANK_HIGHLIGHT_MODE_SUBWORD_MAXSIM,
    "range_pool": rerank_pb.RERANK_HIGHLIGHT_MODE_RANGE_POOL,
    "extractive_qa": rerank_pb.RERANK_HIGHLIGHT_MODE_EXTRACTIVE_QA,
}


def choice(table: dict, value, what: str):
    if isinstance(value, str) and value in table:
        return table[value]
    names = ", ".join(repr(k) for k in table)
    raise ValueError(f"{what} must be one of {names}, not {value!r}")


def highlight_mode(value) -> int:
    """``False`` none, ``True`` the server's pick, or a mode by name."""
    if value is False:
        return rerank_pb.RERANK_HIGHLIGHT_MODE_NONE
    if value is True:
        return rerank_pb.RERANK_HIGHLIGHT_MODE_AUTO
    return choice(HIGHLIGHTS, value, "highlights (or a bool)")


def count(value, what: str, maximum: int | None = None) -> int:
    """A whole number of 0 up to ``maximum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (maximum is not None and value > maximum):
        bound = f"0..{maximum}" if maximum is not None else "0 or more"
        raise ValueError(f"{what} must be a whole number of {bound}, not {value!r}")
    return value


def positive(value, what: str, maximum: int = UINT32_MAX) -> int:
    """A whole number of 1 up to ``maximum``. On the wire 0 means the
    server's default, which a caller asks for by leaving the argument out,
    so an explicit 0 is refused rather than read as that default."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{what} must be a whole number of 1..{maximum} (leave it out for the default), not {value!r}")
    return value


def optional_positive(value, what: str) -> int:
    """``positive`` for an argument whose absence is 0 on the wire."""
    return 0 if value is None else positive(value, what)


def texts(value, what: str) -> list[str]:
    """One str, or an iterable of str (not a mapping, not bytes)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, collections.abc.Mapping):
        raise TypeError(f"{what} must be a str or an iterable of str, not a mapping")
    try:
        out = list(value)
    except TypeError:
        raise TypeError(f"{what} must be a str or an iterable of str, not {type(value).__name__}") from None
    for t in out:
        if not isinstance(t, str):
            raise TypeError(f"each of {what} must be a str, not {type(t).__name__}")
    return out


def name(value, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    return value


def optional_name(value, what: str) -> str:
    return "" if value is None else name(value, what)
