"""Masking as one function, to put in front of a call, a log or a file of your own.

    pip install polanon
    python examples/redact_offline.py

``redact`` takes a text and returns it with tokens in place of personal data and secrets. It uses
the rules alone: no language model, no download and no network. It is one way, since the mapping is
dropped; to put the originals back into an answer keep the result of ``polanon.mask`` instead, which
has ``restore``. Every call numbers its tokens anew. All the data is invented.
"""

from __future__ import annotations

from polanon import mask


def redact(text: str) -> str:
    """Return the text masked by the rules; an error, never the text as it was, when that fails."""
    return mask(text, with_ner=False).anonymized


if __name__ == "__main__":
    print(redact("Jan Kowalski, PESEL 50810112354, tel. 600 100 200, password=Zimorodek7"))
