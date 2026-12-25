"""An XLSX workbook masked cell by cell, with one mapping for the whole workbook.

The workbook is read and written by openpyxl. Its text is masked as one text, rows as lines and
the cells of a row apart by tabs, as :func:`~polanon.docs.extract_text` reads it, so a value
recognised in one cell is masked in every other, on every sheet; each cell then gets its own share
back. A number is read as its digits, so a PESEL kept as a number is masked too, and the cell then
holds the token as text; so is a date, and a number whose format or place tells what it is, see
:mod:`polanon.docs._cells`. A cell with formatting inside it keeps it, run by run, as a DOCX does.

A formula keeps its code; the text in its quotes is masked. Comments, headers, footers, the
targets of links, the titles of charts and the document's properties are masked, and the authors
of comments and of the file are cleared. A chart keeps copies of the cells it draws, which are
dropped: Excel reads the masked cells again when the file is opened, as it does for a chart
openpyxl made. A pivot table keeps a copy of all its source rows, so it is left out of the masked
copy, and its cells stay in the sheet as values, masked like any other. Sheet names are kept as
they are, since formulas refer to them, and so are pictures.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from polanon.docs._cells import (
    MAX_TEXT_CHARS,
    Labels,
    TooMuchError,
    check_workbook,
    quiet,
    refuse_long_text,
)
from polanon.docs._segments import MASKED_TOKEN_RE, Run, Segment, single
from polanon.guards.recognizers_pl import names_birth_dates

#: A string in a formula, its quotes doubled inside: ``"Jan ""Janek"" Kowalski"``.
_FORMULA_STRING = re.compile(r'"((?:[^"]|"")*)"')

#: The copies of cells a chart keeps beside the reference it reads them from.
_CHART_CACHES = frozenset({"strCache", "numCache", "multiLvlStrCache"})


def load(path: Path) -> Any:
    """Read a workbook for masking, its rich text and, for an .xlsm, its macros kept.

    Raises:
        TooMuchError: for a workbook that would fill the memory; it is not read then.
    """
    from openpyxl import load_workbook

    check_workbook(path)
    with quiet():
        return load_workbook(str(path), keep_vba=path.suffix.lower() == ".xlsm", rich_text=True)


def segments(workbook: Any) -> list[Segment]:
    """Every text of the workbook, sheet by sheet, row by row; then comments, links, properties.

    Collecting them also clears the authors of comments and of the file, drops the copies of
    cells that charts keep, and leaves pivot tables out.

    Raises:
        TooMuchError: when the cells come to more text than is masked, as when many of them point
            to one long string.
    """
    found: list[Segment] = []
    extras: list[Segment] = []
    for sheet in workbook.worksheets:
        cells = getattr(sheet, "_cells", None)
        if cells is not None:
            _rows(sheet, cells, found, extras)
            extras.extend(_headers_and_footers(sheet))
            if hasattr(sheet, "_pivots"):
                sheet._pivots = []
        for chart in getattr(sheet, "_charts", ()):
            extras.extend(_chart(chart))
    found.extend(extras)
    found.extend(_properties(workbook))
    refuse_long_text(len(segment.text) + len(segment.end) for segment in found)
    return found


def save(workbook: Any, target: Path) -> None:
    """Write the masked workbook."""
    workbook.save(str(target))


def _rows(sheet: Any, cells: dict[Any, Any], found: list[Segment], extras: list[Segment]) -> None:
    """The cells of a sheet, row by row, and their comments and links into `extras`.

    Only the cells the sheet holds, never the empty ones its dimension claims: a file with cells in
    A1 and XFD1048576 would otherwise be walked through 17 billion of them. In a sheet with a column
    of birth dates the missing cells of a row are tabs, so that its dates stand under their heading.
    """
    row_segments: list[Segment] = []
    current = None
    labels = Labels()
    places = _aligned(cells)
    position = tabs = 0
    for (row, column), cell in sorted(cells.items()):
        if row != current:
            _end_row(found, row_segments)
            row_segments, current, position = [], row, 0
        texts = list(_cell(cell, labels))
        if places and texts:
            gap = places[column] - position
            tabs += gap
            if tabs > MAX_TEXT_CHARS:
                raise TooMuchError
            if gap:
                row_segments.append(Segment(end="\t" * gap))
            for part in texts[:-1]:
                part.end = " | "
            position = places[column] + 1
        row_segments.extend(texts)
        extras.extend(_cell_extras(cell))
    _end_row(found, row_segments)
    if found:
        found[-1].end = "\n\n"


def _aligned(cells: dict[Any, Any]) -> dict[int, int]:
    """Return the place of each column among those in use, for a sheet with a birth date column."""
    if not any(
        isinstance(cell.value, str | list) and names_birth_dates(str(cell.value))
        for cell in cells.values()
    ):
        return {}
    return {column: place for place, column in enumerate(sorted({column for _, column in cells}))}


def _end_row(found: list[Segment], row: list[Segment]) -> None:
    """Close a row: its last cell ends the line."""
    if row:
        row[-1].end = "\n"
        found.extend(row)


def _cell(cell: Any, labels: Labels) -> Iterator[Segment]:
    """The segments of a cell: its text, its number or date as it is shown, or its formula's."""
    from openpyxl.cell.rich_text import CellRichText

    value = cell.value
    if isinstance(value, CellRichText):
        labels.text(cell.row, cell.column, str(value), None)
        yield _rich_text(cell, value)
    elif isinstance(value, str) and cell.data_type == "f":
        yield from _formula(value, lambda text: _set(cell, text, "f"))
    elif isinstance(value, str):
        data_type = cell.data_type
        labels.text(cell.row, cell.column, value, None)
        yield single(value, lambda text: _set(cell, text, data_type), "\t")
    elif isinstance(value, bool):
        return
    elif isinstance(value, int | float | datetime.date):
        text = labels.text(cell.row, cell.column, value, cell.number_format)
        yield single(text, lambda text: _set(cell, text, "s"), "\t")
    elif isinstance(getattr(value, "text", None), str):  # an array formula
        formula = value
        yield from _formula(formula.text, _attribute(formula, "text"))


def _set(cell: Any, text: str, data_type: str) -> None:
    """Put masked text in a cell, as text unless it held a formula."""
    cell.value = text
    cell.data_type = data_type


def _rich_text(cell: Any, value: Any) -> Segment:
    """A cell with formatting inside it: one run per block, each keeping its font.

    The cell gets a new value built from the blocks on every write: changing a block in place
    merges and drops blocks, and the runs after it would write into the wrong ones.
    """
    from openpyxl.cell.rich_text import CellRichText, TextBlock

    blocks = list(value)
    texts = [str(block) for block in blocks]

    def rebuild() -> None:
        parts: list[Any] = [
            text if not isinstance(block, TextBlock) else TextBlock(block.font, text)
            for block, text in zip(blocks, texts, strict=True)
            if text
        ]
        cell.value = CellRichText(parts) if parts else ""

    segment = Segment(end="\t")
    for index, text in enumerate(texts):

        def write(new: str, index: int = index) -> None:
            texts[index] = new
            rebuild()

        segment.runs.append(Run(text, write))
    return segment


def _formula(formula: str, write: Callable[[str], None]) -> Iterator[Segment]:
    """The strings in a formula's quotes, each its own segment; the code around them stays."""
    matches = list(_FORMULA_STRING.finditer(formula))
    texts = [match[1].replace('""', '"') for match in matches]

    def rebuild() -> None:
        parts: list[str] = []
        cursor = 0
        for match, text in zip(matches, texts, strict=True):
            parts.append(formula[cursor : match.start(1)])
            parts.append(text.replace('"', '""'))
            cursor = match.end(1)
        parts.append(formula[cursor:])
        write("".join(parts))

    for index, text in enumerate(texts):
        if not text.strip():
            continue

        def put(new: str, index: int = index) -> None:
            texts[index] = new
            rebuild()

        yield single(text, put, "\t")


def _cell_extras(cell: Any) -> Iterator[Segment]:
    """A cell's comment and link, read after the sheets; the comment's author is cleared."""
    comment = getattr(cell, "comment", None)
    if comment is not None:
        if comment.author:
            comment.author = ""
        if comment.text and comment.text.strip():
            yield single(comment.text, _attribute(comment, "text"))
    link = getattr(cell, "hyperlink", None)
    if link is not None:
        for name in ("target", "tooltip", "display"):
            value = getattr(link, name, None)
            if isinstance(value, str) and value.strip():
                yield single(value, _link_part(link, name))


def _attribute(owner: Any, name: str) -> Callable[[str], None]:
    """Write masked text to an attribute of one of openpyxl's objects."""

    def write(text: str) -> None:
        setattr(owner, name, text)

    return write


def _link_part(link: Any, name: str) -> Callable[[str], None]:
    def write(text: str) -> None:
        if name == "target":
            # A token is no part of an address: it is escaped so the link stays a valid one.
            text = MASKED_TOKEN_RE.sub(lambda match: quote(match[0], safe=""), text)
        setattr(link, name, text)

    return write


_HEADERS_AND_FOOTERS = (
    "oddHeader",
    "oddFooter",
    "evenHeader",
    "evenFooter",
    "firstHeader",
    "firstFooter",
)


def _headers_and_footers(sheet: Any) -> Iterator[Segment]:
    """The text of every header and footer of a sheet, each of its three parts on its own."""
    header_footer = getattr(sheet, "HeaderFooter", None)
    for item_name in _HEADERS_AND_FOOTERS:
        item = getattr(header_footer, item_name, None)
        for part_name in ("left", "center", "right"):
            part = getattr(item, part_name, None)
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                yield single(text, _attribute(part, "text"))


def _chart(chart: Any) -> Iterator[Segment]:
    """A chart's titles and series names, masked, and its copies of the cells it draws, dropped."""
    seen: set[int] = set()
    for root in (chart, *(getattr(chart, name, None) for name in ("title", "x_axis", "y_axis"))):
        yield from _chart_part(root, seen)


#: Where the objects a chart is made of come from: openpyxl's charts and the text in them.
_CHART_MODULES = ("openpyxl.chart", "openpyxl.drawing.text")


def _chart_part(node: Any, seen: set[int]) -> Iterator[Segment]:
    """Walk the objects a chart is made of, by the attributes each one holds."""
    if isinstance(node, list | tuple):
        for item in node:
            yield from _chart_part(item, seen)
        return
    if not type(node).__module__.startswith(_CHART_MODULES) or id(node) in seen:
        return
    seen.add(id(node))
    kind = type(node).__name__
    if kind == "RegularTextRun" and isinstance(getattr(node, "t", None), str):
        if node.t.strip():
            yield single(node.t, _attribute(node, "t"))
        return
    if kind == "SeriesLabel" and isinstance(getattr(node, "v", None), str) and node.v.strip():
        yield single(node.v, _attribute(node, "v"))
    for name, value in list(vars(node).items()):
        if name.startswith("_"):
            continue
        if name in _CHART_CACHES:
            if value is not None:
                setattr(node, name, None)
        else:
            yield from _chart_part(value, seen)


def _properties(workbook: Any) -> Iterator[Segment]:
    """The workbook's title, subject and the like, and its custom properties; authors cleared."""
    properties = workbook.properties
    for name in ("creator", "lastModifiedBy"):
        if getattr(properties, name, None):
            setattr(properties, name, "")
    for name in ("title", "subject", "description", "keywords", "category", "contentStatus"):
        value = getattr(properties, name, None)
        if isinstance(value, str) and value.strip():
            yield single(value, _attribute(properties, name))
    for prop in getattr(workbook, "custom_doc_props", None) or ():
        value = getattr(prop, "value", None)
        if isinstance(value, str) and value.strip():
            yield single(value, _attribute(prop, "value"))
