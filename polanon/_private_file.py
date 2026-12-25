"""Files that hold originals, written so that only their owner can read them."""

from __future__ import annotations

import contextlib
import os


def write_private(path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> None:
    r"""Write text readable by its owner only where the OS allows, lines ending in "\n".

    A file that already exists is narrowed to its owner too before anything is written to it:
    the mode given to `os.open` applies only to a file it creates, and one left at 0644 by an
    earlier run let anyone on the machine read the originals.

    Half a character, a surrogate without its pair, has no bytes in UTF-8 and is written as its
    escape, ``\ud83d``, which JSON reads back as it was. Refused, it raised an error that carried
    the whole text.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    if hasattr(os, "fchmod"):
        with contextlib.suppress(OSError):  # not the file's owner: it keeps what its owner set
            os.fchmod(descriptor, 0o600)
    with open(
        descriptor, "w", encoding=encoding, errors="backslashreplace", newline="\n"
    ) as handle:
        handle.write(text)
