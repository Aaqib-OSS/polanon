"""Values written next to the name of their field: a table, a CSV file, JSON, code, a query string.

The rules read a label right before a value, as a sentence or a form has it. In data the name of
the field stands elsewhere: in quotes before a colon, before "=", in the cell to the left or at the
top of the column. This module only finds which text names which value; what a name says about its
value is for :mod:`polanon.guards._fields` and the secrets guard to tell.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from itertools import pairwise
from typing import NamedTuple


class Named(NamedTuple):
    """A value and the name of its field, with where the value stands in the text."""

    name: str
    start: int
    end: int


#: The longest text read as the name of a field, and the longest line read as a row.
_LONGEST_NAME = 60
_LONGEST_ROW = 5_000
_QUOTES = "\"'"

#: A key in quotes and its value, as JSON, a Python dictionary or a PHP array writes them. Without
#: quotes a value is a number, so ``null`` and a variable's name are none.
_QUOTED_KEY = re.compile(
    r"[\"'`](?P<key>[@$#]?[^\W\d][\w .:/-]{0,59})[\"'`]\s{0,20}(?::|=>?)\s{0,20}"
    r"(?:\"(?P<dq>[^\"\n]{1,200})\"|'(?P<sq>[^'\n]{1,200})'"
    r"|\[(?P<items>[^\[\]{}]{1,1000})\]|(?P<bare>\d(?:[ -]?\d){3,33})(?![\w.]))"
)
_ITEM = re.compile(r"\"(?P<dq>[^\"\n]{1,200})\"|'(?P<sq>[^'\n]{1,200})'")
#: A name before "=", as code, a query string, a log or an XML attribute writes it, ``city=Radom``,
#: or before a colon when the value is in quotes, ``city: "Radom"``. A value without quotes runs to
#: the next separator or the next name; one that a bracket follows is a call, ``Column(String)``.
_ASSIGNED = re.compile(
    r"(?<![\w\"'`.-])(?P<key>[^\W\d][\w.-]{1,59})[ \t]{0,20}"
    r"(?:=[ \t]{0,20}(?:\"(?P<dq>[^\"\n]{1,200})\"|'(?P<sq>[^'\n]{1,200})'"
    r"|(?P<bare>[^\s\"'=,;&|<>(){}\[\]][^\"'=,;&|<>(){}\[\]\n\t]{0,80}?)"
    r"(?=[ \t]*(?:[,;&|<>)}\]\n\t\r]|$)|[ \t]+[^\W\d][\w.-]*=))"
    r"|:[ \t]{0,20}(?:\"(?P<cdq>[^\"\n]{1,200})\"|'(?P<csq>[^'\n]{1,200})'))"
)
#: Spaces between the parts of a query, with the comments among them.
_GAP = r"(?:\s|--[^\n]{0,200}\n|/\*[^*]{0,200}\*/){0,200}+"
#: The columns of an INSERT, up to its first row: ``INSERT INTO k (imie, nazwisko) VALUES``. MySQL
#: also takes ``VALUE``, and it and SQL Server an ``INSERT k (...)`` without "INTO".
_INSERT = re.compile(
    r"(?i)\b(?:INTO|INSERT(?!\s{1,20}INTO\b))\s{1,20}[^();]{1,200}\((?P<columns>[^()]{1,4000})\)"
    rf"{_GAP}(?:OVERRIDING\s{{1,9}}\w{{1,9}}\s{{1,9}}VALUE\s{{1,20}})?VALUES?{_GAP}(?=\()"
)
#: A column compared in a query, where ``=`` alone does not name it: ``nazwisko LIKE 'Żó%'``.
_COMPARED = re.compile(
    r"(?<![\w.])(?P<key>[^\W\d][\w.]{1,59})[\"`\]]?\)?\s{0,9}"
    r"(?:(?:<>|!=|=)\s{0,9}(?:(?i:upper|lower|trim)\s{0,9}\(|(?=N?'))|(?i:(?<=[\s)])(?:NOT\s{1,9})?(?:I?LIKE\s{0,9}|(?P<many>IN\s{0,9}\())))"
    r"(?=\s{0,9}[NE]?')"
)
#: What stands in every such comparison. Looking for the column first reads every word of a text.
_COMPARES = re.compile(r"(?i)(?:[=>]|like|in\s{0,9}\(|(?:upper|lower|trim)\s{0,9}\()\s{0,9}[ne]?'")
#: One value of SQL and what ends it. Without quotes only a number is a value; a call is read over.
_SQL_VALUE = re.compile(
    rf"{_GAP}"
    r"(?:[NnEe]?'(?P<sq>(?:[^'\\]|''|\\.)*+)'"
    r"|\"(?P<dq>[^\"\n]*+)\"|(?P<number>\d(?:[ -]?\d){3,33})(?=\s{0,9}[,)])"
    r"|(?:[^,()'\"]|\((?:[^()']|'[^']*+')*+\))*+)"
)
_NEXT_VALUE = re.compile(rf"{_GAP}" r"(?:::\w{1,30}\s{0,9})?,")
_END_OF_ROW = re.compile(rf"{_GAP}" r"(?:::\w{1,30}\s{0,9})?\)")
_NEXT_ROW = re.compile(rf"{_GAP},{_GAP}(?=\()")
#: The line under the headings of a Markdown table.
_RULE = re.compile(r"[ \t|:]*--[ \t|:-]*")
_CELL = {
    separator: re.compile(
        rf"[ \t]*\"(?:[^\"\n]|\"\")*\"[ \t]*(?=[{separator}]|$)|[^{separator}\n]*"
        if separator != "\t"
        else r"[^\t\n]*"
    )
    for separator in ("\t", "|", ";", ",")
}


def keyed(text: str) -> Iterator[Named]:
    """Yield every value written after a key: ``"city": "Radom"``, ``city=Radom``."""
    for match in _QUOTED_KEY.finditer(text):
        if match["items"] is None:
            yield _named(match, match["key"], ("dq", "sq", "bare"))
            continue
        for item in _ITEM.finditer(text, *match.span("items")):
            yield _named(item, match["key"], ("dq", "sq"))
    if "=" in text or ":" in text:
        for match in _ASSIGNED.finditer(text):
            yield _named(match, match["key"], ("dq", "sq", "bare", "cdq", "csq"))


def in_sql(text: str) -> Iterator[Named]:
    """Yield every value of a query with its column: ``INSERT INTO k (krs) VALUES (123456)``."""
    for match in _INSERT.finditer(text) if "VALUE" in text or "alue" in text else ():
        columns = match["columns"].split(",")
        position: int | None = match.end()
        while position is not None:
            position, values = _sql_values(text, position + 1)
            for column, value in zip(columns, values, strict=False):
                if value is not None:
                    yield Named(column.strip(), *value)
            following = None if position is None else _NEXT_ROW.match(text, position)
            position = None if following is None else following.end()
    if "'" not in text or _COMPARES.search(text) is None:
        return
    for match in _COMPARED.finditer(text):
        if match["many"]:
            values = _sql_values(text, match.end())[1]
        else:
            one = _SQL_VALUE.match(text, match.end())
            values = [] if one is None or one["sq"] is None else [one.span("sq")]
        for start, end in filter(None, values):
            while start < end and text[start] == "%":
                start += 1
            while start < end and text[end - 1] == "%":
                end -= 1
            yield Named(match["key"], start, end)


def _sql_values(text: str, position: int) -> tuple[int | None, list[tuple[int, int] | None]]:
    """Read values up to the closing bracket: where the row ends, if it does, and each value."""
    values: list[tuple[int, int] | None] = []
    while (match := _SQL_VALUE.match(text, position)) is not None:
        group = next((name for name in ("sq", "dq", "number") if match[name]), None)
        values.append(None if group is None else match.span(group))
        after = _NEXT_VALUE.match(text, match.end())
        if after is None:
            end = _END_OF_ROW.match(text, match.end())
            return (None if end is None else end.end()), values
        position = after.end()
    return None, values


def _named(match: re.Match[str], key: str, groups: tuple[str, ...]) -> Named:
    group = next(group for group in groups if match[group] is not None)
    return Named(key, *match.span(group))


def in_cells(text: str, names_a_field: Callable[[str], bool]) -> Iterator[Named]:
    """Yield every cell of a table with the name of its field, from its left or from the top.

    Rows are lines with their cells apart by tabs, "|" or ";". A comma stands in every sentence, so
    lines with commas are a table only under a row of headings, and only while each has as many
    cells as it. A first row of names alone heads its columns, "imie;nazwisko;kwota"; elsewhere a
    cell is named by the one before it, "PESEL;50810112354".

    Args:
        text: the text to read.
        names_a_field: whether a cell is the name of a field, any field a table may have.
    """
    for table in tables(text):
        yield from named_in(text, table, names_a_field)


class Table(NamedTuple):
    """The rows of a table, where each cell stands, what parts them, and a rule under the first."""

    rows: list[list[tuple[int, int]]]
    separator: str
    ruled: bool


def tables(text: str) -> Iterator[Table]:
    """Yield the lines of a text that stand together as rows with one separator between cells."""
    rows: list[list[tuple[int, int]]] = []
    current = ""
    ruled = False
    position = 0
    for line in text.split("\n"):
        start, position = position, position + len(line) + 1
        line = line.rstrip("\r")
        if current == "|" and _RULE.fullmatch(line):
            ruled = ruled or len(rows) == 1
            continue
        separator = _separator(line, current)
        if separator != current:
            if rows:
                yield Table(rows, current, ruled)
            rows, current, ruled = [], separator, False
        if separator:
            rows.append(_cells(line, start, separator))
    if rows:
        yield Table(rows, current, ruled)


def _separator(line: str, current: str) -> str:
    """What keeps the cells of a line apart, the one of the rows above it first."""
    if len(line) > _LONGEST_ROW:
        return ""
    if current and current in line:
        return current
    return next((separator for separator in _CELL if separator in line), "")


def _cells(line: str, start: int, separator: str) -> list[tuple[int, int]]:
    """Where each cell of a row stands in the text, its quotes and the spaces around it left out."""
    cells = []
    for first, last in _parted(line, separator):
        while first < last and line[first] in " \t":
            first += 1
        while first < last and line[last - 1] in " \t":
            last -= 1
        if last - first >= 2 and line[first] in _QUOTES and line[first] == line[last - 1]:
            first, last = first + 1, last - 1
        cells.append((start + first, start + last))
    if separator == "|" and len(cells) > 2:  # "| a | b |" has no cell outside its bars
        cells = cells[line.lstrip().startswith("|") : len(cells) - line.rstrip().endswith("|")]
    return cells


def _parted(line: str, separator: str) -> Iterator[tuple[int, int]]:
    """Where a line is cut into cells. Only a cell in double quotes may hold the separator."""
    position = 0
    if separator == "\t" or '"' not in line:  # nearly every line, and no pattern is needed
        for piece in line.split(separator):
            yield position, position + len(piece)
            position += len(piece) + 1
        return
    while position <= len(line):
        match = _CELL[separator].match(line, position)
        first, last = (position, position) if match is None else match.span()
        yield first, last
        position = last + 1


def named_in(text: str, table: Table, names_a_field: Callable[[str], bool]) -> Iterator[Named]:
    """Yield every cell of one table with the name of its field, as :func:`in_cells` does."""
    rows, separator, ruled = table
    heading = [text[start:end] for start, end in rows[0]]
    if len(rows) > 1 and _heads_columns(
        text, heading, rows[0], rows[1], separator, ruled, names_a_field
    ):
        named = [column for column, name in enumerate(heading) if names_a_field(name)]
        for row in rows[1:]:
            if len(row) != len(heading):
                if separator == ",":
                    return
                continue
            for column in tuple(named):
                start, end = row[column]
                if names_a_field(text[start:end]):
                    named.remove(column)  # another table under this one, with headings of its own
                elif start < end:
                    yield Named(heading[column], start, end)
        return
    if separator == ",":
        return
    for row in rows:
        for (name_start, name_end), (start, end) in pairwise(row):
            name = text[name_start : min(name_end, name_start + _LONGEST_NAME + 1)]
            if start < end and names_a_field(name) and not names_a_field(text[start:end]):
                yield Named(name, start, end)


def _heads_columns(
    text: str,
    heading: list[str],
    first_row: list[tuple[int, int]],
    second: list[tuple[int, int]],
    separator: str,
    ruled: bool,
    names_a_field: Callable[[str], bool],
) -> bool:
    """Whether the first row of a table names its columns, not the first of its values."""
    if not any(names_a_field(name) for name in heading):
        return False
    if ruled:
        return True
    if any(len(name) > _LONGEST_NAME or any(map(str.isdigit, name)) for name in heading):
        return False
    if separator == ",":
        if len(second) != len(heading) or not all(heading):
            return False
        # "Podaj miasto, ulicę" is a sentence: a file has no space after its commas, or only names.
        spaced = any(text[start - 1].isspace() for start, _ in first_row[1:])
        if spaced and not (len(heading) > 2 and all(map(names_a_field, heading))):
            return False
    first = text[slice(*second[0])]
    # "Nazwisko;Lis" over "Stanowisko;Kierownik" is a list of fields, one in a row.
    return not (len(heading) == 2 and names_a_field(first))
