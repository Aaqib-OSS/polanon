"""How much of an Office file is worth reading.

A small file can ask for far more than it holds: one merged range of 17 billion cells, one long
string that a thousand cells point to. What it asks for is counted before it is built.
"""

from __future__ import annotations

import contextlib
import re
import threading
import warnings
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.parsers import expat

#: Characters an Office file may come to once every cell has its text. Masking that many takes
#: minutes, and no contract or register comes near it: it is some ten thousand pages.
MAX_TEXT_CHARS = 20_000_000
#: Cells a masked workbook may hold: each takes close to a kilobyte of memory.
MAX_HELD_CELLS = 1_000_000
#: Cells the merged ranges and the links of a workbook may cover: openpyxl builds an object for
#: each, however small the file is.
MAX_COVERED_CELLS = 250_000
#: Columns one cell of a DOCX table may span. Word itself makes no more than 63.
MAX_SPANNED_COLUMNS = 16_384
#: Elements of XML a DOCX may hold: each takes about half a kilobyte of memory.
MAX_XML_ELEMENTS = 2_000_000


class TooMuchError(Exception):
    """The file asks for more than is read: see :data:`~polanon.docs.extract.UNPACKS_TOO_LARGE`."""


def refuse_long_text(lengths: Iterable[int]) -> None:
    """Refuse a file whose texts come to more characters than are masked.

    Raises:
        TooMuchError: past :data:`MAX_TEXT_CHARS`.
    """
    total = 0
    for length in lengths:
        total += length
        if total > MAX_TEXT_CHARS:
            raise TooMuchError


# --- openpyxl's warnings ---


_WARNINGS_LOCK = threading.RLock()


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Keep the warnings of openpyxl to itself: one quotes the number of a cell it cannot read.

    A PESEL in a cell formatted as a date went to stderr, and into the log of an application that
    captures warnings. The filters of warnings are the process's own, so two files read at once
    would put back each other's: they are read one after another.
    """
    with _WARNINGS_LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# --- what a file asks for ---


@dataclass
class _Counts:
    """What the parts of an Office file hold, counted as their XML streams by."""

    elements: int = 0
    cells: int = 0
    covered: int = 0
    widest: int = 0
    formulas: bool = False


_RANGE = re.compile(r"\$?([A-Za-z]{1,3})\$?(\d+):\$?([A-Za-z]{1,3})\$?(\d+)")


def _area(reference: str) -> int:
    """Return how many cells a range such as ``A1:XFD1048576`` covers."""
    match = _RANGE.fullmatch(reference.strip())
    if match is None:
        return 1
    first, top, last, bottom = match.groups()
    return (abs(column_number(last) - column_number(first)) + 1) * (abs(int(bottom) - int(top)) + 1)


def column_number(letters: str) -> int:
    """Return the number of a column from its letters: 1 for A, 27 for AA."""
    number = 0
    for letter in letters.upper():
        number = number * 26 + ord(letter) - 64
    return number


def _count(path: Path, media: str) -> _Counts:
    """Count what every part of an Office file but its media asks a reader to build.

    The parts are read by expat, the parser openpyxl reads a worksheet with, whatever a part is
    called: a workbook names its worksheets as it likes. A part expat cannot read is left to the
    reader of the file, which fails on it or never looks at it.

    Raises:
        TooMuchError: as soon as one of the limits is passed.
    """
    counts = _Counts()

    def start(tag: str, attributes: dict[str, str]) -> None:
        counts.elements += 1
        name = tag.rsplit(":", 1)[-1]
        if name == "c":
            counts.cells += 1
        elif name == "f":
            counts.formulas = True
        elif name in ("mergeCell", "hyperlink"):
            counts.covered += _area(attributes.get("ref", ""))
        elif name == "gridSpan":
            width = next((v for k, v in attributes.items() if k.rsplit(":", 1)[-1] == "val"), "")
            counts.widest = max(counts.widest, int(width) if width.strip().isdigit() else 0)
        if counts.covered > MAX_COVERED_CELLS or counts.cells > MAX_HELD_CELLS:
            raise TooMuchError

    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.filename.startswith(media):
                continue
            parser = expat.ParserCreate()
            parser.StartElementHandler = start
            with archive.open(member) as part, contextlib.suppress(expat.ExpatError, ValueError):
                parser.ParseFile(part)
    return counts


def check_workbook(path: Path) -> bool:
    """Refuse a workbook that would fill the memory; return whether it holds a formula.

    Raises:
        TooMuchError: for one with too many cells, or merged ranges or links over too many.
    """
    return _count(path, "xl/media/").formulas


def check_document(path: Path, *, tables: bool = False) -> None:
    """Refuse a DOCX that would fill the memory.

    Args:
        path: the file.
        tables: whether the reader gives a merged cell once for every column it spans.

    Raises:
        TooMuchError: for one with too many elements, or a table cell that spans too many columns.
    """
    counts = _count(path, "word/media/")
    if counts.elements > MAX_XML_ELEMENTS or (tables and counts.widest > MAX_SPANNED_COLUMNS):
        raise TooMuchError
