"""A Python client library for turbo-kserve over its gRPC API.

    from turboembed import Client

    with Client("localhost:8081") as client:
        vectors = client.embed("all-minilm-l6-v2", ["first text", "second text"])

The generated stubs underneath are the ``turboembed_proto`` package; the
client's ``analysis`` and ``inference`` stubs, and ``stub()`` for any
other service, call over the same channel with the same token, lane and
deadline.
"""

from ._channel import Tls
from ._errors import StepFailed, TurboError
from .client import Client
from .results import Document, Embeddings, Highlight, Reranked, Span

try:
    from ._version import __version__
except ImportError:  # a source checkout, not an installed wheel
    __version__ = "0+source"

__all__ = [
    "Client",
    "Document",
    "Embeddings",
    "Highlight",
    "Reranked",
    "Span",
    "StepFailed",
    "Tls",
    "TurboError",
    "__version__",
]
