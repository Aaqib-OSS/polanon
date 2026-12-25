"""What the cells of a workbook say, and how much of a file is worth reading.

Excel keeps a number apart from the way it shows it. A PESEL that starts with a zero, as every one
of somebody born in the years 2000-2009 does, is kept as a number of ten digits whose format puts
the zero back, and a birth date as a count of days. Read as it is kept, neither is recognised as
what it is, so a cell is read here as its reader sees it.

A small file can ask for far more than it holds: one merged range of 17 billion cells, one long
string that a thousand cells point to. What it asks for is counted before it is built.
"""

from __future__ import annotations

import contextlib
import datetime
import re
import threading
import warnings
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from xml.parsers import expat

from polanon.guards.recognizers_pl import is_valid_nip, is_valid_pesel
from polanon.types import MaskingUnavailableError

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


# --- a cell as Excel shows it ---


#: What a number format shows as it is written: ``\\-``, ``"PESEL "``; and what it leaves out.
_FORMAT_PART = re.compile(r'\\(.)|"([^"]*)"|\[[^\]]*\]|[_*].|(.)', re.DOTALL)


@lru_cache(maxsize=256)
def _pattern(number_format: str) -> tuple[str, ...] | None:
    """Return the digits and separators of a format such as ``00-000``, or None for another kind.

    Each part is ``"0"``, ``"#"`` or text to show between them. A format of amounts, with a decimal
    point, thousands or a percent sign, says nothing about an identifier.
    """
    parts: list[str] = []
    for escaped, quoted, plain in _FORMAT_PART.findall(number_format.split(";", 1)[0]):
        if plain:
            if plain not in "0#?-/ ()+":
                return None
            parts.append("#" if plain == "?" else plain)
        elif escaped or quoted:
            parts.append(f"'{escaped or quoted}")
    if sum(part in ("0", "#") for part in parts) < 2:
        return None
    return tuple(parts)


def _formatted(digits: str, number_format: str) -> str:
    """Write a whole number the way its format does: 950 under ``00-000`` is "00-950"."""
    parts = _pattern(number_format)
    if parts is None:
        return digits
    first = next(index for index, part in enumerate(parts) if part in ("0", "#"))
    left = digits
    shown: list[str] = []
    for index in range(len(parts) - 1, -1, -1):
        part = parts[index]
        if part not in ("0", "#"):
            shown.append(part.removeprefix("'"))
        elif index == first:
            shown.append(left or ("0" if part == "0" else ""))
        else:
            shown.append(left[-1:] or ("0" if part == "0" else ""))
            left = left[:-1]
    return "".join(reversed(shown)).strip()


def shown(value: Any, number_format: str | None, *, pesel: bool = False) -> str:
    """Return a cell's value as text, as its reader sees it.

    Args:
        value: what the cell holds: text, a number, a date.
        number_format: the cell's format, which gives a number its zeros and separators back.
        pesel: whether the cell stands under or after the word "PESEL".
    """
    if isinstance(value, str):
        return value
    if isinstance(value, datetime.datetime):
        # A date is kept with the time 00:00, which no one wrote.
        return value.date().isoformat() if value.time() == datetime.time() else str(value)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    if isinstance(value, float):
        if not value.is_integer() or abs(value) >= 1e30:  # no identifier is that long
            return str(value)
        value = int(value)
    if value < 0:
        return str(value)
    digits = str(value)
    formatted = _formatted(digits, number_format or "")
    if formatted != digits:
        return formatted
    return _with_lost_zeros(digits, pesel)


def _with_lost_zeros(digits: str, labelled: bool) -> str:
    """Give a PESEL back the zeros a number loses, where nothing but its digits tells of them.

    Ten digits are a PESEL without its zero when they pass its checksum and its date and are no NIP.
    Eight or nine, and a number that could be a NIP as well, need the word "PESEL" beside them.
    """
    if not 8 <= len(digits) <= 10 or not is_valid_pesel(digits.zfill(11)):
        return digits
    if labelled or (len(digits) == 10 and not is_valid_nip(digits)):
        return digits.zfill(11)
    return digits


#: The longest cell read as a label of the cells under and after it.
_LONGEST_LABEL = 60


@dataclass
class Labels:
    """Which cells of a sheet stand under or right after the word "PESEL", read in order."""

    columns: set[int] = field(default_factory=set)
    after: tuple[int, int] = (0, 0)

    def text(self, row: int, column: int, value: Any, number_format: str | None) -> str:
        """Return a cell as :func:`shown` does, with what the cells before it said."""
        if isinstance(value, str):
            if len(value) <= _LONGEST_LABEL and "pesel" in value.lower():
                self.columns.add(column)
                self.after = (row, column + 1)
            return value
        near = column in self.columns or self.after == (row, column)
        return shown(value, number_format, pesel=near)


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
    doctype: bool = False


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

    def doctype(*_: Any) -> None:
        counts.doctype = True

    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.filename.startswith(media):
                continue
            parser = expat.ParserCreate()
            parser.StartElementHandler = start
            parser.StartDoctypeDeclHandler = doctype
            with archive.open(member) as part, contextlib.suppress(expat.ExpatError, ValueError):
                parser.ParseFile(part)
    return counts


def _refuse_doctype(counts: _Counts) -> None:
    """Refuse a file that declares a DTD, whose entities can hold text that no part shows.

    Neither Word nor Excel writes one, and the standard forbids it.
    """
    if counts.doctype:
        raise MaskingUnavailableError(
            "a part of the file declares a document type (DTD), which no Office program writes and "
            "which can hide text from the masking; nothing of it is written"
        )


def check_workbook(path: Path) -> bool:
    """Refuse a workbook that would fill the memory; return whether it holds a formula.

    Raises:
        TooMuchError: for one with too many cells, or merged ranges or links over too many.
        MaskingUnavailableError: for one that declares a DTD.
    """
    counts = _count(path, "xl/media/")
    _refuse_doctype(counts)
    return counts.formulas


def check_document(path: Path, *, tables: bool = False) -> None:
    """Refuse a DOCX that would fill the memory.

    Args:
        path: the file.
        tables: whether the file is read as text, which gives a merged cell once for every column
            it spans. Otherwise it is masked.

    Raises:
        TooMuchError: for one with too many elements, or a table cell that spans too many columns.
        MaskingUnavailableError: for one to mask that declares a DTD.
    """
    counts = _count(path, "word/media/")
    if counts.elements > MAX_XML_ELEMENTS or (tables and counts.widest > MAX_SPANNED_COLUMNS):
        raise TooMuchError
    if not tables:
        _refuse_doctype(counts)
