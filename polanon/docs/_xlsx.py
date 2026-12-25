"""An XLSX workbook masked cell by cell, with one mapping for the whole workbook.

The workbook is read and written by openpyxl. Its text is masked as one text, rows as lines and
the cells of a row apart by tabs, as :func:`~polanon.docs.extract_text` reads it, so a value
recognised in one cell is masked in every other, on every sheet; each cell then gets its own share
back. A number is read as its digits, so a PESEL kept as a number is masked too, and the cell then
holds the token as text; so is a date, and a number whose format or place tells what it is, see
:mod:`polanon.docs._cells`. A cell with formatting inside it keeps it, run by run, as a DOCX does.

A formula keeps its code; the texts in its quotes and its long numbers are masked, and so is its
last result, which is left out when it was worked out from a masked cell. Everything else openpyxl
writes into the copy is read by :mod:`polanon.docs._places`: links, filters, drop-down lists,
conditional formatting, names, scenarios, charts and properties. The titles of sheets, the names of
cells and the columns of tables are masked too, and the formulas that use them follow. The authors
of comments, of scenarios and of the file are cleared.

A chart keeps copies of the cells it draws, which are dropped: Excel reads the masked cells again
when the file is opened, as it does for a chart openpyxl made. A link to another workbook loses its
path and its copies too. A pivot table keeps a copy of all its source rows, so it is left out of the
masked copy, and its cells stay in the sheet as values, masked like any other. Macros, controls and
the ribbon are left out: no rule reads a compiled macro. Pictures are kept as they are.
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
    Renamed,
    Result,
    areas_read,
    number,
    reading_masked_cells,
    results_of,
    with_results,
)
from polanon.docs._ooxml import drop_notes, sweep
from polanon.docs._places import Places, as_title
from polanon.docs._segments import MASKED_TOKEN_RE, Run, Segment, single
from polanon.guards.recognizers_pl import names_birth_dates

logger = logging.getLogger(__name__)

#: A string in a formula, its quotes doubled inside: ``"Jan ""Janek"" Kowalski"``; or a number as
#: long as an identifier. The titles of sheets are passed over: they may hold a quote or a number.
_IN_FORMULA = re.compile(
    r"""'(?:[^']|'')+'(?=!)|"(?P<text>(?:[^"]|"")*)"|(?<![\w.$!:\]])(?P<number>\d{8,15})(?![\w.(!:\[])"""
)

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
        headings: each column of a table with its name, the cell that shows it, if any, and the
            table it is in: the title of the sheet and the table's place among its tables.
        places: the texts outside the cells; see :mod:`polanon.docs._places`.
        titles: the masked title of each sheet that has one, by the title it had.
        macros: whether the file holds macros, controls or a ribbon, which the copy does not.
    """

    workbook: Any
    results: dict[str, dict[str, Result]] = field(default_factory=dict)
    masked: set[_Place] = field(default_factory=set)
    headings: list[tuple[Any, str, Any, tuple[str, int]]] = field(default_factory=list)
    places: Places | None = None
    titles: dict[str, str] = field(default_factory=dict)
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
        MaskingUnavailableError: for one that declares a DTD.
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
        book.headings.extend(
            (column, name, cell, (sheet.title, table))
            for column, name, cell, table in _table_headings(sheet)
        )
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
    _leave_out(workbook)
    book.places = Places(_formula)
    book.places.walk(workbook)
    book.places.unresolved(_codes(book), _known_names(book))
    extras.extend(_custom_properties(workbook))
    extras.extend(book.places.segments)
    extras.extend(_titles(book))
    extras.extend(_theme(workbook))
    found.extend(extras)
    refuse_long_text(len(segment.text) + len(segment.end) for segment in found)
    return found


def save(book: Book, target: Path) -> None:
    """Write the masked workbook, with the results of its formulas that hold nothing masked."""
    from openpyxl.workbook.properties import CalcProperties

    workbook = book.workbook
    kept = _results_to_keep(book)
    parts = {
        f"xl/worksheets/sheet{number}.xml": kept[sheet.title]
        for number, sheet in enumerate(workbook.worksheets, 1)
        if sheet.title in kept
    }
    _rename(book)
    _within_limits(workbook)
    if book.macros:
        logger.warning("the masked copy of the workbook is written without its macros and controls")
    macro_enabled = target.suffix.lower() == ".xlsm"
    if not parts and not macro_enabled:
        workbook.save(str(target))
        return
    if parts:
        # A result kept, or left out, is worked out anew by Excel as soon as it opens the copy.
        workbook.calculation = workbook.calculation or CalcProperties()
        workbook.calculation.fullCalcOnLoad = True
    written = io.BytesIO()
    workbook.save(written)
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


def _codes(book: Book) -> Iterator[str]:
    """The code of every formula, in the cells and beside them."""
    for sheet in book.workbook.worksheets:
        for cell in getattr(sheet, "_cells", {}).values():
            if cell.data_type == "f":
                code = cell.value if isinstance(cell.value, str) else _array_code(cell.value)
                if code:
                    yield code
            link = getattr(cell, "hyperlink", None)
            if link is not None and "!" in (link.location or ""):
                yield link.location
    for read, _ in book.places.formulas if book.places else ():
        yield read() or ""


def _known_names(book: Book) -> set[str]:
    """Every name the workbook's own parts give, which is masked there, in lowercase."""
    workbook = book.workbook
    known = {name for _, name, _, _ in book.headings}
    for owner in (workbook, *workbook.worksheets):
        known.update(owner.defined_names)
    for sheet in workbook._sheets:
        known.add(sheet.title)
        known.update(table.displayName for table in getattr(sheet, "tables", {}).values())
    for link in workbook._external_links:
        outside = link.externalBook
        known.update(getattr(getattr(outside, "sheetNames", None), "sheetName", ()))
        known.update(name.name for name in getattr(outside, "definedNames", None) or ())
    return {name.lower() for name in known if name}


def _leave_out(workbook: Any) -> None:
    """Clear who made the workbook, and drop what it copied from cells and from other files."""
    for name in ("creator", "lastModifiedBy"):
        if getattr(workbook.properties, name, None):
            setattr(workbook.properties, name, "")
    workbook.code_name = None  # the name a macro calls the workbook by, and below a sheet
    for sheet in workbook._sheets:
        properties = getattr(sheet, "sheet_properties", None)
        if properties is not None:
            properties.codeName = None
        for scenario in getattr(getattr(sheet, "scenarios", None), "scenario", ()):
            scenario.user = None
        for chart in getattr(sheet, "_charts", ()):
            _drop_caches(chart, set())
        for filtered in (
            getattr(sheet, "auto_filter", None),
            *(table.autoFilter for table in getattr(sheet, "tables", {}).values()),
        ):
            if filtered is not None:
                # A filter by date holds the date, which no label stands beside.
                filtered.filterColumn = [
                    column
                    for column in filtered.filterColumn
                    if not (column.filters is not None and column.filters.dateGroupItem)
                ]
    for place, link in enumerate(workbook._external_links, 1):
        if link.externalBook is not None:
            link.externalBook.sheetDataSet = None
        if link.file_link is not None:
            link.file_link.Target = f"external{place}.xlsx"


def _custom_properties(workbook: Any) -> Iterator[Segment]:
    """The properties somebody added: a name, then a value the name may tell the kind of."""
    from openpyxl.packaging.custom import StringProperty

    properties = workbook.custom_doc_props.props
    for index, item in enumerate(properties):

        def name(text: str, index: int = index) -> None:
            properties[index].name = text

        def write(text: str, index: int = index) -> None:
            # A token is no number and no date.
            properties[index] = StringProperty(name=properties[index].name, value=text)

        if item.name:
            yield single(item.name, name, ": ")
        if item.value is not None and not isinstance(item.value, bool):
            yield single(shown(item.value, None), write)


def _titles(book: Book) -> Iterator[Segment]:
    """The title of every sheet, a chart's among them."""
    for sheet in book.workbook._sheets:

        def write(text: str, old: str = sheet.title) -> None:
            book.titles[old] = text

        yield single(sheet.title, write)


def _theme(workbook: Any) -> Iterator[Segment]:
    """The texts of the theme, such as its name, which openpyxl copies as it is."""
    from lxml import etree

    if not workbook.loaded_theme:
        return
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.fromstring(workbook.loaded_theme, parser)

    def touch() -> None:
        workbook.loaded_theme = etree.tostring(root, encoding="UTF-8", standalone=True)

    drop_notes(root, touch)
    yield from sweep(root, touch, set())


def _rename(book: Book) -> None:
    """Give sheets, names and columns their masked names, and write them into the formulas."""
    workbook = book.workbook
    places = book.places
    renamed = (
        Renamed(dict(places.sheets), dict(places.columns), dict(places.identifiers))
        if places
        else None
    )
    if places is None or renamed is None:
        return
    used: dict[tuple[str, int], set[str]] = {}
    for column, old, cell, table in book.headings:
        new = column.name
        if cell is not None:
            masked = (cell.parent.title, cell.row, cell.column) in book.masked
            new = str(cell.value) if masked else old
        column.name = _unlike(new, used.setdefault(table, set()), 255)
        if cell is not None and column.name != str(cell.value):
            cell.value = column.name  # Excel wants the columns of a table all different
        if column.name != old:
            renamed.columns[old.lower()] = column.name
    taken = {sheet.title.lower() for sheet in workbook._sheets}
    for sheet in workbook._sheets:
        if sheet.title in book.titles:
            old = sheet.title
            sheet.title = _unlike(as_title(book.titles[old]), taken, 31)
            renamed.sheets[old.lower()] = sheet.title
    if not renamed.any():
        return
    for owner in (workbook, *workbook.worksheets):
        for name in list(owner.defined_names.values()):
            if name.name.lower() in renamed.names:
                del owner.defined_names[name.name]
                name.name = renamed.names[name.name.lower()]
                owner.defined_names[name.name] = name
    for sheet in workbook.worksheets:
        for listed in list(sheet.tables.values()):
            new = renamed.names.get(listed.displayName.lower())
            if new is not None:
                sheet.tables.pop(listed.name, None)
                listed.name = listed.displayName = new
                sheet.tables[new] = listed
        for cell in sheet._cells.values():
            if cell.data_type == "f":
                if isinstance(cell.value, str):
                    cell.value = renamed.in_code(cell.value)
                    cell.data_type = "f"
                elif (code := _array_code(cell.value)) is not None:
                    cell.value.text = renamed.in_code(code)
            if cell.hyperlink is not None and cell.hyperlink.location:
                cell.hyperlink.location = renamed.in_code(cell.hyperlink.location)
    for link in workbook._external_links:
        for name in getattr(link.externalBook, "definedNames", None) or ():
            name.name = renamed.names.get(name.name.lower(), name.name)
    for read, write in places.formulas:
        code = read()
        if code:
            write(renamed.in_code(code))


def _unlike(name: str, taken: set[str], longest: int) -> str:
    """Return a name unlike the ones taken, in any letter case, and add it to them."""
    if len(name) > longest:
        name = "Arkusz"
    unique, number = name, 2
    while unique.lower() in taken:
        unique, number = f"{name}{number}", number + 1
    taken.add(unique.lower())
    return unique


#: The longest texts Excel reads in a rule for the values of a cell.
_LONGEST = {"promptTitle": 32, "errorTitle": 32, "prompt": 255, "error": 225}


def _within_limits(workbook: Any) -> None:
    """Drop the hints of drop-down lists that tokens made too long for Excel to open the file."""
    for sheet in workbook.worksheets:
        validations = getattr(sheet, "data_validations", None)
        if validations is None:
            continue
        for rule in validations.dataValidation:
            for name, longest in _LONGEST.items():
                if len(getattr(rule, name) or "") > longest:
                    setattr(rule, name, None)
        validations.dataValidation = [
            rule
            for rule in validations.dataValidation
            if not (rule.formula1 or "").startswith('"') or len(rule.formula1) <= 257
        ]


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
    masked = set(book.masked)
    if book.places and book.places.constants:
        # A name may stand for a value that was masked: what reads one is not known to be clean.
        masked |= {place for place, code in formulas.items() if areas_read(code, place[0]) is None}
    unsure = reading_masked_cells(formulas, masked, book.workbook.sheetnames)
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


def _table_headings(sheet: Any) -> Iterator[tuple[Any, str, Any, int]]:
    """Each column of the sheet's tables, its name, the cell that shows it, and its table."""
    from openpyxl.utils import range_boundaries

    for place, table in enumerate(getattr(sheet, "tables", {}).values()):
        left, top, _, _ = range_boundaries(table.ref)
        for offset, column in enumerate(table.tableColumns):
            cell = sheet._cells.get((top, left + offset))
            if table.headerRowCount == 0 or cell is None or str(cell.value) != column.name:
                cell = None
            yield column, column.name, cell, place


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
    """The strings in a formula's quotes and its long numbers; the code around them stays.

    A number that is masked becomes a string, as a masked cell does, so ``=B4=44051401359`` still
    compares two things that are equal.
    """
    matches = [match for match in _IN_FORMULA.finditer(formula) if match.lastgroup]
    texts = [
        shown(int(match["number"]), None) if match["number"] else match["text"].replace('""', '"')
        for match in matches
    ]
    masked: dict[int, str] = {}

    def rebuild() -> None:
        parts: list[str] = []
        cursor = 0
        for index, match in enumerate(matches):
            if index in masked:
                parts.append(formula[cursor : match.start()])
                parts.append('"' + masked[index].replace('"', '""') + '"')
                cursor = match.end()
        parts.append(formula[cursor:])
        write("".join(parts))

    for index, text in enumerate(texts):
        if not text.strip():
            continue

        def put(new: str, index: int = index) -> None:
            masked[index] = new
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
        if link.location and "!" in link.location:
            # A place in the workbook, 'Jan Kowalski'!A1: its sheet is renamed as in a formula.
            yield from _formula(link.location, _attribute(link, "location"))
        elif link.location and link.location.strip():
            yield single(link.location, _attribute(link, "location"))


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


def _drop_caches(node: Any, seen: set[int]) -> None:
    """Drop the copies of cells a chart keeps, in every object it is made of."""
    if isinstance(node, list | tuple):
        for item in node:
            _drop_caches(item, seen)
        return
    if not type(node).__module__.startswith("openpyxl.chart") or id(node) in seen:
        return
    seen.add(id(node))
    for name, value in list(vars(node).items()):
        if name in _CHART_CACHES:
            if value is not None:
                setattr(node, name, None)
        else:
            _drop_caches(value, seen)
