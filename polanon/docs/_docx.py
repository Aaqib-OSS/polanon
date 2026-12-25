"""A DOCX file masked in place: every text it keeps, each run in its own formatting.

The file is a ZIP archive of XML parts. Every part that holds text is read: the body with its tables
and text boxes, the headers and footers, the footnotes, endnotes and comments, and what Word keeps
without showing it: text deleted with changes tracked, the codes of fields such as a ``mailto:``
link, the targets of links, the alternative text of pictures, the data that content controls are
bound to, and the document's properties. All of it is masked as one text with one mapping, and
each paragraph gets its share back run by run, so the formatting of every run stays: a value that
runs across several runs is written into the first, in its formatting, and the others lose the
part of it they held. Every other part, pictures included, is copied as it is.

Who wrote, changed or commented on the document is cleared rather than masked: the author of the
file, of every tracked change and of every comment. A login or a nickname is not recognised as a
name, and the document reads no worse without them.
"""

from __future__ import annotations

import posixpath
import shutil
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from polanon.docs._cells import check_document, refuse_long_text
from polanon.docs._segments import MASKED_TOKEN_RE, Run, Segment, single

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
#: The same elements in a file saved as a "Strict Open XML Document" (ISO 29500 Strict).
_STRICT = "{http://purl.oclc.org/ooxml/wordprocessingml/main}"
_W15 = "{http://schemas.microsoft.com/office/word/2012/wordml}"
_XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
_CONTENT_TYPES = "{http://schemas.openxmlformats.org/package/2006/content-types}"
_RELATIONSHIPS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_CORE = "{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}"
_DC = "{http://purl.org/dc/elements/1.1/}"
_EXTENDED = "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}"
_VT = "{http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes}"
_CUSTOM = "{http://schemas.openxmlformats.org/officeDocument/2006/custom-properties}"

#: The endings of the content types of the parts that hold a story: the body, a header, a footer,
#: the footnotes, the endnotes, the comments, and the building blocks of the glossary.
_STORIES = (
    ".main+xml",
    ".header+xml",
    ".footer+xml",
    ".footnotes+xml",
    ".endnotes+xml",
    ".comments+xml",
    ".glossary+xml",
)
#: The last word of the relationships that lead to them.
_STORY_LINKS = frozenset({
    "officeDocument", "header", "footer", "footnotes", "endnotes", "comments", "glossaryDocument",
})  # fmt: skip
_CORE_PROPERTIES = "application/vnd.openxmlformats-package.core-properties+xml"
_EXTENDED_PROPERTIES = "application/vnd.openxmlformats-officedocument.extended-properties+xml"
_CUSTOM_PROPERTIES = "application/vnd.openxmlformats-officedocument.custom-properties+xml"

#: Properties that name who wrote or last saved the file: cleared.
_PEOPLE = frozenset({_DC + "creator", _CORE + "lastModifiedBy", _EXTENDED + "Manager"})
#: Properties that describe the document in words: masked.
_WORDS = frozenset(
    {
        _DC + "title",
        _DC + "subject",
        _DC + "description",
        _DC + "identifier",
        _CORE + "keywords",
        _CORE + "category",
        _CORE + "contentStatus",
        _EXTENDED + "Company",
        _EXTENDED + "HyperlinkBase",
    }
)
#: The strings of the variant types properties keep their values in.
_STRINGS = frozenset({_VT + "lpwstr", _VT + "lpstr", _VT + "bstr"})

#: What a run's elements read as, for the ones that are not text of their own.
_SEPARATORS = {_W + "tab": "\t", _W + "ptab": "\t", _W + "cr": "\n", _W + "noBreakHyphen": "-"}


class Package:
    """A DOCX file, with the parts that hold text parsed and the rest left in the archive."""

    def __init__(self, path: Path) -> None:
        """Read the archive's directory and parse every part that holds text.

        Raises:
            zipfile.BadZipFile, lxml.etree.XMLSyntaxError and the like: for a damaged file. The
                caller turns them into :data:`~polanon.docs.extract.UNREADABLE`.
            ValueError: for a file whose text this module would not see; turned into the same.
            TooMuchError: for one that would fill the memory; it is not parsed then.
        """
        from lxml import etree

        check_document(path)
        self.path = path
        self._parser = etree.XMLParser(resolve_entities=False, no_network=True)
        self.trees: dict[str, Any] = {}
        self.changed: set[str] = set()
        with zipfile.ZipFile(path) as archive:
            self.members = archive.infolist()
            names = {member.filename for member in self.members}
            types = self._content_types(archive)
            for name in sorted(names, key=_reading_order(types)):
                kind = types.get(name.lower(), "")
                if _holds_text(name, kind):
                    self.trees[name] = etree.fromstring(archive.read(name), self._parser)
        self.types = types
        self._refuse_unread_stories()

    def _refuse_unread_stories(self) -> None:
        """Refuse a file whose text :func:`_story` would not see, rather than copy it unmasked.

        A "Strict Open XML Document" keeps the content types of an ordinary DOCX and names every
        element in another namespace, so each of its parts read as a story without any text.

        Raises:
            ValueError: for a story written in another namespace, for one whose content type is not
                a story's, and for a file with no body.
        """
        names = {member.filename.lower() for member in self.members}
        for part, root in self.trees.items():
            if part.lower().endswith(".rels"):
                for target in _stories_named(part, root):
                    if target in names and not self.types.get(target, "").endswith(_STORIES):
                        raise ValueError("a header, footer or note is not marked as one")
        bodies = 0
        for name, root in self.trees.items():
            kind = self.types.get(name.lower(), "")
            if kind.endswith(_STORIES):
                bodies += kind.endswith(".main+xml")
                strict = next(root.iter(_STRICT + "*"), None)
                if strict is not None or not str(root.tag).startswith(_W):
                    raise ValueError("a part of the document is not in the namespace this reads")
        if not bodies:
            raise ValueError("the file names no part as the document's body")

    def _content_types(self, archive: zipfile.ZipFile) -> dict[str, str]:
        """Return the content type of every part, by its name in lowercase."""
        from lxml import etree

        root = etree.fromstring(archive.read("[Content_Types].xml"), self._parser)
        defaults = {
            element.get("Extension", "").lower(): element.get("ContentType", "")
            for element in root.iter(_CONTENT_TYPES + "Default")
        }
        overrides = {
            element.get("PartName", "").lstrip("/").lower(): element.get("ContentType", "")
            for element in root.iter(_CONTENT_TYPES + "Override")
        }
        types = {}
        for member in archive.infolist():
            name = member.filename.lower()
            extension = name.rsplit(".", 1)[-1] if "." in name else ""
            # A content type means the same in any letter case.
            types[name] = overrides.get(name, defaults.get(extension, "")).lower()
        return types

    def segments(self) -> list[Segment]:
        """Every text the file keeps, in reading order: the body first, the properties last.

        Collecting them also clears every author in the parts it reads.
        """
        found: list[Segment] = []
        for name, root in self.trees.items():
            kind = self.types.get(name.lower(), "")
            touch = self._toucher(name)
            if kind.endswith(_STORIES):
                found.extend(_story(root, touch))
                _clear_authors(root, touch)
            elif name.lower().endswith(".rels"):
                found.extend(_external_targets(root, touch))
            elif kind in (_CORE_PROPERTIES, _EXTENDED_PROPERTIES, _CUSTOM_PROPERTIES):
                found.extend(_properties(root, touch))
            elif kind.endswith(".people+xml"):
                _clear_people(root, touch)
            else:  # the data content controls are bound to
                found.extend(_custom_xml(root, touch))
        refuse_long_text(len(segment.text) + len(segment.end) for segment in found)
        return found

    def _toucher(self, name: str) -> Callable[[], None]:
        def touch() -> None:
            self.changed.add(name)

        return touch

    def save(self, target: Path) -> None:
        """Write the archive to `target`: the parts that changed anew, the others as they were."""
        from lxml import etree

        with (
            zipfile.ZipFile(self.path) as source,
            zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive,
        ):
            for member in self.members:
                info = zipfile.ZipInfo(member.filename, member.date_time)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = member.external_attr
                if member.filename in self.changed:
                    data = etree.tostring(
                        self.trees[member.filename], encoding="UTF-8", standalone=True
                    )
                    archive.writestr(info, data)
                    continue
                with source.open(member) as reader, archive.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer)


def _holds_text(name: str, kind: str) -> bool:
    """Whether a part holds text this module masks or authors it clears."""
    lowered = name.lower()
    if lowered.endswith(".rels"):
        return True
    if kind.endswith(_STORIES) and ("wordprocessingml" in kind or "ms-word" in kind):
        return True
    if kind in (_CORE_PROPERTIES, _EXTENDED_PROPERTIES, _CUSTOM_PROPERTIES):
        return True
    if kind.endswith(".people+xml"):
        return True
    # The data store of content controls; its itemProps parts only name schemas.
    return lowered.startswith("customxml/item") and not lowered.startswith("customxml/itemprops")


def _stories_named(name: str, relationships: Any) -> Iterator[str]:
    """The parts a ``.rels`` part calls the document, a header, a note and so on, in lowercase.

    Word finds a header by its relationship, so one whose content type says something else is
    shown, or offered for repair, though nothing here would read it.
    """
    folder = posixpath.dirname(posixpath.dirname(name))
    for link in relationships.iter(_RELATIONSHIPS + "Relationship"):
        kind = link.get("Type", "").rsplit("/", 1)[-1]
        if kind in _STORY_LINKS and link.get("TargetMode") != "External":
            target = posixpath.join("/", folder, link.get("Target", ""))
            yield posixpath.normpath(target).lstrip("/").lower()


def _reading_order(types: dict[str, str]) -> Callable[[str], tuple[int, str]]:
    """Sort the body first, then the other stories, the relationships and the properties."""

    def order(name: str) -> tuple[int, str]:
        kind = types.get(name.lower(), "")
        if kind.endswith(".main+xml"):
            return 0, name
        if kind.endswith(_STORIES):
            return 1, name
        return 2, name

    return order


def _story(root: Any, touch: Callable[[], None]) -> Iterator[Segment]:
    """The segments of a story part: every paragraph, its deleted text, codes and link tips.

    A paragraph is its own runs only: a text box anchored in one of them holds paragraphs of its
    own, which come after it.
    """
    runs_of: dict[Any, list[tuple[Any, bool]]] = {}
    for run in root.iter(_W + "r"):
        paragraph, deleted = _place_of(run)
        if paragraph is not None:
            runs_of.setdefault(paragraph, []).append((run, deleted))
    for paragraph in root.iter(_W + "p"):
        shown = Segment()
        removed = Segment()
        codes = Segment()
        for run, deleted in runs_of.get(paragraph, ()):
            for child in run:
                tag = child.tag
                if tag == _W + "t":
                    (removed if deleted else shown).runs.append(_text_run(child, touch))
                elif tag == _W + "delText":
                    removed.runs.append(_text_run(child, touch))
                elif tag in (_W + "instrText", _W + "delInstrText"):
                    codes.runs.append(_text_run(child, touch))
                elif tag == _W + "br":
                    if child.get(_W + "type") in (None, "textWrapping"):
                        (removed if deleted else shown).runs.append(Run("\n"))
                elif tag in _SEPARATORS:
                    (removed if deleted else shown).runs.append(Run(_SEPARATORS[tag]))
        yield shown
        if removed.text.strip():
            yield removed
        if codes.text.strip():
            yield codes
        for element in paragraph.iter(_W + "fldSimple", _W + "hyperlink"):
            if _place_of(element)[0] is not paragraph:
                continue
            name = _W + "instr" if element.tag == _W + "fldSimple" else _W + "tooltip"
            if element.get(name):
                yield single(element.get(name), _attribute(element, name, touch))
    for element in root.iter():
        if not isinstance(element.tag, str) or element.tag.rsplit("}", 1)[-1] not in (
            "docPr",
            "cNvPr",
        ):
            continue
        for name in ("descr", "title", "name"):
            if element.get(name):
                yield single(element.get(name), _attribute(element, name, touch))


def _place_of(element: Any) -> tuple[Any, bool]:
    """Return the paragraph an element is in, and whether it lies in text deleted or moved away."""
    deleted = False
    parent = element.getparent()
    while parent is not None and parent.tag != _W + "p":
        if parent.tag in (_W + "del", _W + "moveFrom"):
            deleted = True
        parent = parent.getparent()
    return parent, deleted


def _text_run(element: Any, touch: Callable[[], None]) -> Run:
    """A run of text kept in an element's text, with its spaces kept when it is written back."""

    def write(text: str) -> None:
        element.text = text
        element.set(_XML_SPACE, "preserve")
        touch()

    return Run(element.text or "", write)


def _attribute(element: Any, name: str, touch: Callable[[], None]) -> Callable[[str], None]:
    def write(text: str) -> None:
        element.set(name, text)
        touch()

    return write


def _clear_authors(root: Any, touch: Callable[[], None]) -> None:
    """Clear who made each tracked change and wrote each comment, and their initials."""
    for element in root.iter():
        for name in (_W + "author", _W + "initials"):
            if element.get(name):
                element.set(name, "")
                touch()


def _clear_people(root: Any, touch: Callable[[], None]) -> None:
    """Clear the list of the people who changed or commented on the document, and their logins."""
    for element in list(root.iter(_W15 + "person")):
        if element.get(_W15 + "author"):
            element.set(_W15 + "author", "")
        for presence in list(element.iter(_W15 + "presenceInfo")):
            element.remove(presence)
        touch()


def _external_targets(root: Any, touch: Callable[[], None]) -> Iterator[Segment]:
    """The targets of links that leave the file, such as ``mailto:`` addresses."""
    for relationship in root.iter(_RELATIONSHIPS + "Relationship"):
        target = relationship.get("Target")
        if relationship.get("TargetMode") == "External" and target:

            def write(text: str, element: Any = relationship) -> None:
                # A token is no part of an address: it is escaped so the link stays a valid one.
                element.set("Target", MASKED_TOKEN_RE.sub(lambda m: quote(m[0], safe=""), text))
                touch()

            yield single(target, write)


def _properties(root: Any, touch: Callable[[], None]) -> Iterator[Segment]:
    """The document's properties: its title, subject, company and the like, and custom ones."""
    for element in root.iter():
        if element.tag in _PEOPLE:
            if element.text:
                element.text = ""
                touch()
        elif (
            (element.tag in _WORDS or (element.tag in _STRINGS and _a_value(element)))
            and element.text
            and element.text.strip()
        ):
            yield single(element.text, _element_text(element, touch))


def _a_value(element: Any) -> bool:
    """Whether a string is the value of a custom property or a title of the document's parts.

    The other strings of the properties are labels Word writes, such as "Title".
    """
    parent = element.getparent()
    while parent is not None:
        if parent.tag in (_EXTENDED + "TitlesOfParts", _CUSTOM + "property"):
            return True
        parent = parent.getparent()
    return False


def _custom_xml(root: Any, touch: Callable[[], None]) -> Iterator[Segment]:
    """Every text in the data a content control is bound to, which Word shows in its place."""
    for element in root.iter():
        if isinstance(element.tag, str) and element.text and element.text.strip():
            yield single(element.text, _element_text(element, touch))


def _element_text(element: Any, touch: Callable[[], None]) -> Callable[[str], None]:
    def write(text: str) -> None:
        element.text = text
        touch()

    return write
