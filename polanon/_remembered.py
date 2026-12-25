"""What a guard remembers a text by: a digest under a key of this process, apart for each client.

The spaCy guard and the arbiter remember what they found in a text, since a chat sends its whole
history with every call. Two things follow from remembering, and this module narrows both:

- A plain SHA-256 of a short text names it: every PESEL can be hashed in under a second. The digest
  is an HMAC under a key drawn when the process starts, so one that got out of the process, into a
  crash report say, cannot be matched against guesses. Whoever reads the whole memory of the process
  finds the key there too.
- A text read before is answered sooner, which tells whoever shares the memory that somebody sent
  it. What one client sent is remembered for that client alone: see :func:`remembered_for`.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import secrets
from collections.abc import Iterator
from contextvars import ContextVar

_KEY = secrets.token_bytes(32)

_client: ContextVar[str] = ContextVar("polanon_client", default="")


@contextlib.contextmanager
def remembered_for(client: str) -> Iterator[None]:
    """Remember the texts masked inside for `client` alone, and find only what it sent before.

    It holds for the calling thread and for what :func:`asyncio.to_thread` starts from it.
    """
    before = _client.set(client)
    try:
        yield
    finally:
        _client.reset(before)


def text_digest(text: str) -> str:
    """The digest a text is remembered by, for the client it is masked for."""
    # The client is hashed first, to one length, so no client and text read as another pair.
    client = hashlib.sha256(_client.get().encode("utf-8", "surrogatepass")).digest()
    return hmac.new(_KEY, client + text.encode("utf-8", "surrogatepass"), "sha256").hexdigest()
