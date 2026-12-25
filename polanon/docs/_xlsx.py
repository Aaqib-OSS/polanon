"""An XLSX workbook masked cell by cell, with one mapping for the whole workbook.

The workbook is read and written by openpyxl. Its text is masked as one text, rows as lines and
the cells of a row apart by tabs, as :func:`~polanon.docs.extract_text` reads it, so a value
recognised in one cell is masked in every other, on every sheet; each cell then gets its own share
back. A number is read as its digits, so a PESEL kept as a number is masked too, and the cell then
holds the token as text; so is a date, and a number whose format or place tells what it is, see
:mod:`polanon.docs._cells`. A cell with formatting inside it keeps it, run by run, as a DOCX does.

A formula keeps its code; the text in its quotes is masked, and so is its last result, which is
left out when it was worked out from a masked cell. The name a table keeps of each of its columns
follows the masked heading. Comments, headers, footers, the
targets of links, the titles of charts and the document's properties are masked, and the authors
of comments and of the file are cleared. A chart keeps copies of the cells it draws, which are
dropped: Excel reads the masked cells again when the file is opened, as it does for a chart
openpyxl made. A pivot table keeps a copy of all its source rows, so it is left out of the masked
copy, and its cells stay in the sheet as values, masked like any other. Sheet names are kept as
they are, since formulas refer to them, and so are pictures. Macros, controls and the ribbon are
left out: no rule reads a compiled macro.
"""

from __future__ import annotations

import datetime
import io
import logging
import re
import shutil
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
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
    shown,
)
from polanon.docs._formulas import (
    Result,
    number,
    reading_masked_cells,
    results_of,
    with_results,
)
from polanon.docs._segments import MASKED_TOKEN_RE, Run, Segment, single
from polanon.guards.recognizers_pl import names_birth_dates

logger = logging.getLogger(__name__)

#: A string in a formula, its quotes doubled inside: ``"Jan ""Janek"" Kowalski"``.
_FORMULA_STRING = re.compile(r'"((?:[^"]|"")*)"')

#: The copies of cells a chart keeps beside the reference it reads them from.
_CHART_CACHES = frozenset({"strCache", "numCache", "multiLvlStrCache"})


#: A cell of a workbook: the title of its sheet, its row and its column.
_Place = tuple[str, int, int]


@dataclass
class Book:
    """A workbook read for masking, and what openpyxl does not keep of it.

    Attributes:
        workbook: openpyxl's workbook.
        results: the last results of its formulas, by sheet and by the name of the cell.
        masked: the cells something was masked in.
        headings: each column of a table with the cell that names it.
        macros: whether the file holds macros, controls or a ribbon, which the copy does not.
    """

    workbook: Any
    results: dict[str, dict[str, Result]] = field(default_factory=dict)
    masked: set[_Place] = field(default_factory=set)
    headings: list[tuple[Any, Any]] = field(default_factory=list)
    macros: bool = False

    def set(self, cell: Any, value: Any, data_type: str | None = None) -> None:
        """Put masked text in a cell, as text unless it held a formula."""
        cell.value = value
        if data_type is not None:
            cell.data_type = data_type
        self.masked.add((cell.parent.title, cell.row, cell.column))


#: The parts of an .xlsm that run or start something.
_MACROS = re.compile(r"(?i)xl/(?:vba|ctrlProps/|activeX/)|customUI/")


def load(path: Path) -> Book:
    """Read a workbook for masking, its rich text kept.

    Raises:
        TooMuchError: for a workbook that would fill the memory; it is not read then.
    """
    from openpyxl.reader.excel import ExcelReader

    has_formulas = check_workbook(path)
    with quiet():
        # What openpyxl's load_workbook does; the reader also knows which part each sheet is.
        reader = ExcelReader(str(path), keep_vba=False, rich_text=True)
        reader.read()
        parts = {sheet.name: rel.target for sheet, rel in reader.parser.find_sheets()}
    book = Book(reader.wb)
    with zipfile.ZipFile(path) as archive:
        book.macros = any(_MACROS.match(name) for name in archive.namelist())
    for sheet in book.workbook.worksheets:
        if has_formulas and sheet.title in parts:
            book.results[sheet.title] = results_of(path, parts[sheet.title])
        book.headings.extend(_table_headings(sheet))
    return book


def segments(book: Book) -> list[Segment]:
    """Every text of the workbook, sheet by sheet, row by row; then comments, links, properties.

    Collecting them also clears the authors of comments and of the file, drops the copies of
    cells that charts keep, and leaves pivot tables out.

    Raises:
        TooMuchError: when the cells come to more text than is masked, as when many of them point
            to one long string.
    """
    workbook = book.workbook
    found: list[Segment] = []
    extras: list[Segment] = []
    for sheet in workbook.worksheets:
        cells = getattr(sheet, "_cells", None)
        if cells is not None:
            _rows(book, cells, found, extras)
            extras.extend(_headers_and_footers(sheet))
            if hasattr(sheet, "_pivots"):
                sheet._pivots = []
        for chart in getattr(sheet, "_charts", ()):
            extras.extend(_chart(chart))
    found.extend(extras)
    found.extend(_properties(workbook))
    refuse_long_text(len(segment.text) + len(segment.end) for segment in found)
    return found


def save(book: Book, target: Path) -> None:
    """Write the masked workbook, with the results of its formulas that hold nothing masked."""
    from openpyxl.workbook.properties import CalcProperties

    workbook = book.workbook
    for column, cell in book.headings:
        if (cell.parent.title, cell.row, cell.column) in book.masked:
            column.name = str(cell.value)
    kept = _results_to_keep(book)
    if book.macros:
        logger.warning("the masked copy of the workbook is written without its macros and controls")
    macro_enabled = target.suffix.lower() == ".xlsm"
    if not kept and not macro_enabled:
        workbook.save(str(target))
        return
    if kept:
        # A result kept, or left out, is worked out anew by Excel as soon as it opens the copy.
        workbook.calculation = workbook.calculation or CalcProperties()
        workbook.calculation.fullCalcOnLoad = True
    written = io.BytesIO()
    workbook.save(written)
    parts = {
        f"xl/worksheets/sheet{number}.xml": kept[sheet.title]
        for number, sheet in enumerate(workbook.worksheets, 1)
        if sheet.title in kept
    }
    with (
        zipfile.ZipFile(written) as source,
        zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for member in source.infolist():
            if member.filename in parts:
                sheet_xml = with_results(source.read(member), parts[member.filename])
                archive.writestr(member.filename, sheet_xml, zipfile.ZIP_DEFLATED)
                continue
            if macro_enabled and member.filename == "[Content_Types].xml":
                # Excel opens no .xlsm that calls itself an .xlsx, macros or none.
                types = source.read(member).replace(_XLSX_TYPE, _XLSM_TYPE)
                archive.writestr(member.filename, types, zipfile.ZIP_DEFLATED)
                continue
            with source.open(member) as reader, archive.open(member.filename, "w") as writer:
                shutil.copyfileobj(reader, writer)


_XLSX_TYPE = b"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
_XLSM_TYPE = b"application/vnd.ms-excel.sheet.macroEnabled.main+xml"


def _results_to_keep(book: Book) -> dict[str, dict[str, Result]]:
    """Return the results to write: none worked out from a masked cell, unless it is a token."""
    if not any(book.results.values()):
        return {}
    formulas: dict[_Place, str] = {}
    for sheet in book.workbook.worksheets:
        for (row, column), cell in getattr(sheet, "_cells", {}).items():
            if cell.data_type == "f":
                code = cell.value if isinstance(cell.value, str) else _array_code(cell.value)
                # The code of a data table is in other cells: like a name, it does not tell.
                formulas[sheet.title, row, column] = code or "?"
    unsure = reading_masked_cells(formulas, book.masked, book.workbook.sheetnames)
    kept: dict[str, dict[str, Result]] = {}
    for sheet, row, column in formulas:
        name = _cell_name(row, column)
        result = book.results.get(sheet, {}).get(name)
        if result is not None and ((sheet, row, column) not in unsure or result.only_tokens()):
            kept.setdefault(sheet, {})[name] = result
    return kept


def _array_code(value: Any) -> str | None:
    """The code of an array formula, or None for a data table's."""
    text = getattr(value, "text", None)
    return text if isinstance(text, str) else None


def _cell_name(row: int, column: int) -> str:
    from openpyxl.utils import get_column_letter

    return f"{get_column_letter(column)}{row}"


def _table_headings(sheet: Any) -> Iterator[tuple[Any, Any]]:
    """Each column of the sheet's tables with the cell that names it, as Excel wants them alike."""
    from openpyxl.utils import range_boundaries

    for table in getattr(sheet, "tables", {}).values():
        if table.headerRowCount == 0:
            continue
        left, top, _, _ = range_boundaries(table.ref)
        for offset, column in enumerate(table.tableColumns):
            cell = sheet._cells.get((top, left + offset))
            if cell is not None and str(cell.value) == column.name:
                yield column, cell


def _rows(book: Book, cells: dict[Any, Any], found: list[Segment], extras: list[Segment]) -> None:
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
        texts = list(_cell(book, cell, labels))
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


def _cell(book: Book, cell: Any, labels: Labels) -> Iterator[Segment]:
    """The segments of a cell: its text, its number or date as it is shown, or its formula's."""
    from openpyxl.cell.rich_text import CellRichText

    value = cell.value
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, CellRichText):
        labels.text(cell.row, cell.column, str(value), None)
        yield _rich_text(book, cell, value)
    elif cell.data_type == "f":
        yield from _formula_cell(book, cell, labels)
    elif isinstance(value, str):
        data_type = cell.data_type
        labels.text(cell.row, cell.column, value, None)
        yield single(value, lambda text: book.set(cell, text, data_type), "\t")
    elif isinstance(value, int | float | datetime.date):
        text = labels.text(cell.row, cell.column, value, cell.number_format)
        yield single(text, lambda text: book.set(cell, text, "s"), "\t")


def _formula_cell(book: Book, cell: Any, labels: Labels) -> Iterator[Segment]:
    """A formula's last result, as the cell shows it, and the strings in its code."""
    result = book.results.get(cell.parent.title, {}).get(_cell_name(cell.row, cell.column))
    if result is not None and (text := _result_text(cell, result, labels)):
        yield single(text, _attribute(result, "masked"), "\t")
    value = cell.value
    if isinstance(value, str):
        yield from _formula(value, lambda text: book.set(cell, text, "f"))
    elif (code := _array_code(value)) is not None:

        def write(text: str) -> None:
            value.text = text
            book.set(cell, value, "f")

        yield from _formula(code, write)


def _result_text(cell: Any, result: Result, labels: Labels) -> str | None:
    """Return a formula's result as text, or None for one that says nothing: an error, a yes."""
    from openpyxl.styles.numbers import is_date_format
    from openpyxl.utils.datetime import from_excel

    if result.kind in ("b", "e"):
        return None
    value: Any = number(result.raw) if result.kind == "n" else result.raw
    if result.kind == "n" and value is not None and is_date_format(cell.number_format):
        try:
            value = from_excel(value, cell.parent.parent.epoch)
        except (OverflowError, ValueError):
            pass  # a number no date has, such as a PESEL
        else:
            return shown(value, None)
    if value is None:
        return result.raw
    return labels.text(cell.row, cell.column, value, cell.number_format)


def _rich_text(book: Book, cell: Any, value: Any) -> Segment:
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
        book.set(cell, CellRichText(parts) if parts else "")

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
