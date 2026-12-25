"""Every place a DOCX or a workbook keeps a text in, one PESEL each: none is in the masked copy.

The list of places is what an audit found copied unread, and places nobody had listed: the masking
goes by a list of the markup that passes, so a place it has never heard of is masked as well.
"""

import re
import zipfile

import pytest

from polanon import Anonymizer, default_guards
from polanon.docs import mask_file
from polanon.types import MaskingUnavailableError

pytest.importorskip("docx")
pytest.importorskip("openpyxl")

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006"
R = f"{OFFICE}/relationships"
DRAWING = "http://schemas.openxmlformats.org/drawingml/2006"
TYPE = "application/vnd.openxmlformats-officedocument"
NAMESPACES = {
    "w": W,
    "r": R,
    "v": "urn:schemas-microsoft-com:vml",
    "o": "urn:schemas-microsoft-com:office:office",
    "m": f"{OFFICE}/math",
}
PESEL = "50810112354"


@pytest.fixture(scope="module")
def anonymizer():
    return Anonymizer(default_guards(with_ner=False))


def _rewrite(path, changes=None, parts=None):
    """Change parts of an archive by name, and add new ones."""
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    for name, change in (changes or {}).items():
        members[name] = change(members[name].decode()).encode()
    for name, data in (parts or {}).items():
        members[name] = data.encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def _docx(path, body="", parts=None, links="", types="", settings="", app="", doctype=""):
    """A DOCX with this XML in its body, its settings and its properties."""
    from docx import Document

    Document().save(str(path))
    declared = " ".join(f'xmlns:{prefix}="{uri}"' for prefix, uri in NAMESPACES.items())
    document = f"{doctype}<w:document {declared}><w:body>{body}</w:body></w:document>"
    changes = {
        "word/document.xml": lambda _: document,
        "word/_rels/document.xml.rels": lambda x: x.replace("</Rel", links + "</Rel"),
        "word/settings.xml": lambda x: x.replace("</w:settings>", settings + "</w:settings>"),
        "docProps/app.xml": lambda x: re.sub(r"<Template>.*?</Template>", app, x),
        "[Content_Types].xml": lambda x: x.replace("</Types>", types + "</Types>"),
    }
    _rewrite(path, changes, parts)
    return path


def _link(identifier: str, kind: str, target: str, mode: str = "") -> str:
    return f'<Relationship Id="{identifier}" Type="{R}/{kind}" Target="{target}"{mode}/>'


def _type(part: str, kind: str) -> str:
    return f'<Override PartName="/{part}" ContentType="{kind}"/>'


def test_a_number_in_an_entity_of_a_dtd_is_refused(tmp_path, anonymizer):
    """The number stood in the DTD, which was copied with an empty mapping."""
    source = _docx(
        tmp_path / "a.docx",
        body="<w:p><w:r><w:t>&x;</w:t></w:r></w:p>",
        doctype=f"<!DOCTYPE w [<!ENTITY x '{PESEL}'>]>",
    )
    target = tmp_path / "kopia.docx"
    with pytest.raises(MaskingUnavailableError, match="DTD"):
        mask_file(source, target, anonymizer)
    assert not target.exists()
