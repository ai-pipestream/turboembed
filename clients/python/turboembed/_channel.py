"""The channel a Client calls over: the target, TLS, and the metadata and
deadline every call carries, including calls made through a raw stub."""

from __future__ import annotations

import collections
import ipaddress
import math
from dataclasses import dataclass

import grpc

PRIORITY_HEADER = "x-turbo-priority"
AUTH_HEADER = "authorization"
PRIORITIES = ("interactive", "bulk")

# What the Rust client decodes (clients/rust/src/remote.rs), and the
# server's default request cap (docs/grpc.md).
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class Tls:
    """TLS for an ``https://`` target, mutual TLS when given a client identity.

    ``root_certificates`` is the PEM CA bundle that verifies the server,
    the system roots when ``None``. ``certificate_chain`` and
    ``private_key`` are the client's PEM identity for mutual TLS, both or
    neither. ``server_name`` checks the server's certificate for that name
    instead of the target's host.
    """

    root_certificates: bytes | None = None
    certificate_chain: bytes | None = None
    private_key: bytes | None = None
    server_name: str | None = None

    def __post_init__(self) -> None:
        if (self.certificate_chain is None) != (self.private_key is None):
            raise ValueError("certificate_chain and private_key go together for mutual TLS")


@dataclass(frozen=True)
class Target:
    """A parsed target: the address gRPC dials, its host, and whether TLS."""

    address: str
    host: str
    secure: bool


def parse_target(target: str, tls: Tls | None) -> Target:
    """``host:port``, ``http://host:port`` or ``https://host:port``.

    A bare address is plaintext unless ``tls`` is given; ``http://`` with
    ``tls`` is a contradiction and refused, as is any other scheme.
    """
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty host:port")
    raw = target.strip()
    scheme, sep, rest = raw.partition("://")
    if not sep:
        scheme, rest = "", raw
    scheme = scheme.lower()
    if scheme not in ("", "http", "https"):
        raise ValueError(f"unsupported target scheme {scheme!r} in {target!r}; use host:port, http:// or https://")
    if scheme == "http" and tls is not None:
        raise ValueError(f"target {target!r} is http:// but TLS settings were given")
    address = rest.rstrip("/")
    if not address or "/" in address:
        raise ValueError(f"target {target!r} must be host:port with no path")
    return Target(address=address, host=_host(address), secure=scheme == "https" or tls is not None)


def _host(address: str) -> str:
    if address.startswith("["):
        end = address.find("]")
        if end < 0:
            raise ValueError(f"unterminated IPv6 address in {address!r}")
        return address[1:end]
    if address.count(":") > 1:
        return address  # a bare IPv6 address without a port
    return address.rsplit(":", 1)[0] if ":" in address else address


def is_loopback(host: str) -> bool:
    """``localhost`` or a loopback IPv4 or IPv6 address."""
    if host.lower() in ("localhost", "localhost."):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_token_transport(target: Target, token: str | None) -> None:
    """A bearer token goes only over TLS or to a loopback address, the rule
    the Rust client keeps (clients/rust/src/remote_auth.rs)."""
    if token is None:
        return
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, not {type(token).__name__}")
    if not token.strip():
        raise ValueError("token must not be blank")
    if not target.secure and not is_loopback(target.host):
        raise ValueError(
            f"refusing to send a bearer token over plaintext to {target.address}; "
            "use https:// (tls=...) or a loopback address"
        )


def check_priority(priority: str) -> str:
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {PRIORITIES}, not {priority!r}")
    return priority


def check_call_timeout(timeout) -> None:
    """Refuse a per-call timeout that is not a finite, non-zero number.

    grpcio treats 0 as a deadline of now and still returns the response when
    the server answers immediately, so 0 does not expire; it ends an
    infinite or NaN timeout at once with ``DEADLINE_EXCEEDED``. ``None``
    keeps the client's own deadline. A negative timeout is already spent
    and the call ends with ``DEADLINE_EXCEEDED``.
    """
    if timeout is None:
        return
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError(f"timeout must be a number of seconds or None, not {type(timeout).__name__}")
    if not math.isfinite(timeout):
        raise ValueError(f"timeout must be a finite number of seconds (leave it out for the client's), not {timeout!r}")
    if timeout == 0:
        raise ValueError(
            "timeout of 0 does not expire a call; pass a positive number of seconds, or a negative one to expire"
        )


class _CallDetails(
    collections.namedtuple(
        "_CallDetails", ("method", "timeout", "metadata", "credentials", "wait_for_ready", "compression")
    ),
    grpc.ClientCallDetails,
):
    pass


class _Defaults(
    grpc.UnaryUnaryClientInterceptor,
    grpc.UnaryStreamClientInterceptor,
    grpc.StreamUnaryClientInterceptor,
    grpc.StreamStreamClientInterceptor,
):
    """Adds the client's headers a call does not set itself, and its
    default deadline to a call that has none."""

    def __init__(self, headers: list[tuple[str, str]], timeout: float | None) -> None:
        self._headers = headers
        self._timeout = timeout
        self._closed = False

    def close(self) -> None:
        """Refuse every later call. A call on the closed intercepted channel
        below crashes the process inside the generated stub instead of
        raising, so the refusal happens here, before the channel is touched."""
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    def _details(self, d: grpc.ClientCallDetails) -> _CallDetails:
        if self._closed:
            raise ValueError("client is closed")
        metadata = list(d.metadata or ())
        present = {k.lower() for k, _ in metadata}
        metadata.extend((k, v) for k, v in self._headers if k not in present)
        timeout = d.timeout if d.timeout is not None else self._timeout
        # A raw stub sets its deadline here, the same place the token and
        # the lane are added, so timeout=0 cannot skip this refusal.
        check_call_timeout(timeout)
        return _CallDetails(d.method, timeout, metadata, d.credentials, d.wait_for_ready, d.compression)

    def intercept_unary_unary(self, continuation, details, request):
        return continuation(self._details(details), request)

    def intercept_unary_stream(self, continuation, details, request):
        return continuation(self._details(details), request)

    def intercept_stream_unary(self, continuation, details, requests):
        return continuation(self._details(details), requests)

    def intercept_stream_stream(self, continuation, details, requests):
        return continuation(self._details(details), requests)


def open_channel(
    target: Target,
    tls: Tls | None,
    token: str | None,
    priority: str,
    timeout: float | None,
    max_message_bytes: int,
    options: list[tuple[str, object]],
) -> tuple[grpc.Channel, grpc.Channel, _Defaults]:
    """The raw channel, the same channel with the defaults on every call,
    and the defaults interceptor that carries the closed refusal."""
    opts = [
        ("grpc.max_receive_message_length", max_message_bytes),
        ("grpc.max_send_message_length", max_message_bytes),
        *options,
    ]
    if target.secure:
        tls = tls or Tls()
        if tls.server_name:
            opts.append(("grpc.ssl_target_name_override", tls.server_name))
        creds = grpc.ssl_channel_credentials(tls.root_certificates, tls.private_key, tls.certificate_chain)
        raw = grpc.secure_channel(target.address, creds, options=opts)
    else:
        raw = grpc.insecure_channel(target.address, options=opts)
    headers = [(PRIORITY_HEADER, priority)]
    if token is not None:
        headers.append((AUTH_HEADER, f"Bearer {token.strip()}"))
    defaults = _Defaults(headers, timeout)
    return raw, grpc.intercept_channel(raw, defaults), defaults
