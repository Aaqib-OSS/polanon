"""Quotation marks at the ends of a name, which are no part of it.

A language model reads a quotation mark as a letter of the name next to it. Of "do sądu „Sąd
Rejonowy, I Wydział Cywilny”" the Polish model found "„Sąd Rejonowy" and "I Wydział Cywilny”".
Each reached one character past the court's name, so the pipeline masked a name it leaves
readable (see :mod:`polanon.institutions`), and the mark went into the token. A value kept with
its marks is also another value than the name: "„Zorzabud”" got a token, and the "Zorzabud" of
the next sentence went to the model as written.

So a mark at an end of a name is cut off, with the spaces next to it, unless the mark it pairs
with stands inside the name: "Spółdzielnia „Zorza”" and "„ABC” Sp. z o.o." keep theirs, as
contracts and registers write them. A pair around the whole name goes: "„Kowalski i Wspólnicy”"
is "Kowalski i Wspólnicy". Nothing but marks and spaces is ever cut.

Only names are read so: a person, an organisation, a place and the judge's context. An
identifier, an address or a secret stays as its guard found it, and so does what the denylist or
the mapping store of an index asked for, letter for letter.
"""

from __future__ import annotations

from polanon.allowlist import NAME_TYPES, PROTECTED_SOURCES
from polanon.types import Span

#: The marks that close what each mark opens. Polish writes U+201E with U+201D, U+201A with
#: U+2019, and guillemets pointing inwards; German closes with U+201C and U+2018, English opens
#: with them, French points its guillemets outwards. A keyboard has one mark for both ends, and a
#: text typed with one key closes U+201D or U+2019 with itself.
_CLOSED_BY: dict[str, str] = {
    "\u201e": "\u201d\u201c",
    "\u201c": "\u201d",
    "\u201d": "\u201d",
    "\u201a": "\u2019\u2018",
    "\u2018": "\u2019",
    "\u2019": "\u2019",
    "\u00ab": "\u00bb",
    "\u00bb": "\u00ab",
    "\u2039": "\u203a",
    "\u203a": "\u2039",
    '"': '"',
    "'": "'",
}

#: Every quotation mark read here; each may open a quotation, and all but two may close one.
QUOTATION_MARKS = frozenset(_CLOSED_BY)

#: Marks that are an apostrophe between two letters: "O'Brien", "Harry\u2019ego".
_APOSTROPHES = "'\u2019"


def bare_name(text: str, start: int, end: int) -> tuple[int, int]:
    """Return the range of a name without the quotation marks around it.

    A mark at an end is cut when nothing inside the range pairs with it, and both are when they
    pair with each other; the spaces next to a cut mark go with it. A range of marks alone comes
    back empty.
    """
    while start < end and (text[start] in QUOTATION_MARKS or text[end - 1] in QUOTATION_MARKS):
        pairs = _pairs(text, start, end)
        if text[start] in QUOTATION_MARKS and pairs.get(start, end - 1) == end - 1:
            if start in pairs:
                end = _without_spaces_before(text, start + 1, end - 1)
            start = _without_spaces_after(text, start + 1, end)
        elif text[end - 1] in QUOTATION_MARKS and end - 1 not in pairs:
            end = _without_spaces_before(text, start, end - 1)
        else:
            break
    return start, end


def unquoted(name: str) -> str:
    """Return a name without the quotation marks around it, as :func:`bare_name` reads them."""
    start, end = bare_name(name, 0, len(name))
    return name[start:end]


def without_quotes(spans: list[Span], text: str) -> list[Span]:
    """Return the detections with the quotation marks around a name left out of it.

    A detection of nothing but marks is dropped. The rest come back as they are: see the module's
    docstring for which detections are names.
    """
    kept: list[Span] = []
    for span in spans:
        if span.entity_type not in NAME_TYPES or span.source in PROTECTED_SOURCES:
            kept.append(span)
            continue
        start, end = bare_name(text, span.start, span.end)
        if (start, end) == (span.start, span.end):
            kept.append(span)
        elif start < end:
            kept.append(Span(start, end, span.entity_type, span.score, span.source))
    return kept


def _pairs(text: str, start: int, end: int) -> dict[int, int]:
    """Pair the quotation marks of a range, and return where the other mark of each pair stands.

    A mark closes the last one still open when it may close it, and opens a quotation of its own
    otherwise, so a quotation inside another is paired too. A mark left without its other half is
    absent from the result. An apostrophe between two letters is no quotation mark.
    """
    opened: list[int] = []
    pairs: dict[int, int] = {}
    for index in range(start, end):
        mark = text[index]
        if mark not in QUOTATION_MARKS or _is_apostrophe(text, index):
            continue
        if opened and mark in _CLOSED_BY[text[opened[-1]]]:
            opening = opened.pop()
            pairs[opening], pairs[index] = index, opening
        else:
            opened.append(index)
    return pairs


def _is_apostrophe(text: str, index: int) -> bool:
    """Return whether the mark at `index` stands between two letters, as an apostrophe does."""
    return (
        text[index] in _APOSTROPHES
        and 0 < index < len(text) - 1
        and text[index - 1].isalnum()
        and text[index + 1].isalnum()
    )


def _without_spaces_after(text: str, start: int, end: int) -> int:
    while start < end and text[start].isspace():
        start += 1
    return start


def _without_spaces_before(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1].isspace():
        end -= 1
    return end
