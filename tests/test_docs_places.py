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
from tests.docs_files import archive_text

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


def _pesel(number: int) -> str:
    """An invented PESEL with a valid checksum, another for every number."""
    digits = f"{50 + number % 49}{1 + number % 12:02d}{1 + number % 28:02d}{1000 + number * 37:04d}"
    total = sum(int(c) * w for c, w in zip(digits, (1, 3, 7, 9) * 3, strict=False))
    return digits + str(-total % 10)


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


def _run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


def _link(identifier: str, kind: str, target: str, mode: str = "") -> str:
    return f'<Relationship Id="{identifier}" Type="{R}/{kind}" Target="{target}"{mode}/>'


def _type(part: str, kind: str) -> str:
    return f'<Override PartName="/{part}" ContentType="{kind}"/>'


#: Where a text goes in a document: "{}" stands for it. The key of a part is the file's own name.
BODY = {
    "a control's title": '<w:sdt><w:sdtPr><w:alias w:val="{}"/></w:sdtPr><w:sdtContent/></w:sdt>',
    "a control's tag": '<w:sdt><w:sdtPr><w:tag w:val="{}"/></w:sdtPr><w:sdtContent/></w:sdt>',
    "a list's item": "<w:sdt><w:sdtPr><w:dropDownList>"
    '<w:listItem w:displayText="{}" w:value="1"/></w:dropDownList></w:sdtPr></w:sdt>',
    "a form's hint": '<w:p><w:r><w:fldChar w:fldCharType="begin"><w:ffData>'
    '<w:helpText w:val="{}"/></w:ffData></w:fldChar></w:r></w:p>',
    "a form's default": '<w:p><w:r><w:fldChar w:fldCharType="begin"><w:ffData><w:textInput>'
    '<w:default w:val="{}"/></w:textInput></w:ffData></w:fldChar></w:r></w:p>',
    "a shape's description": '<w:p><w:r><w:pict><v:shape id="a" alt="{}"/></w:pict></w:r></w:p>',
    "a watermark": '<w:p><w:r><w:pict><v:shape id="b"><v:textpath string="{}"/></v:shape>'
    "</w:pict></w:r></w:p>",
    "an equation": "<w:p><m:oMath><m:r><m:t>{}</m:t></m:r></m:oMath></w:p>",
    "a bookmark": '<w:p><w:bookmarkStart w:id="1" w:name="{}"/><w:bookmarkEnd w:id="1"/></w:p>',
    "a table's description": '<w:tbl><w:tblPr><w:tblDescription w:val="{}"/></w:tblPr></w:tbl>',
    # Below, places nobody had listed.
    "an element nobody knows": '<w:p><x:p xmlns:x="urn:x">{}</x:p></w:p>',
    "an attribute nobody knows": '<w:p><x:p xmlns:x="urn:x" x:a="{}"/></w:p>',
    "an attribute of markup": '<w:p><w:pPr><w:jc w:val="{}"/></w:pPr></w:p>',
    "a text between elements": "<w:p>{}</w:p>",
    "a run outside a paragraph": "<w:r><w:t>{}</w:t></w:r>",
    "an XML comment": "<w:p><!-- {} --></w:p>",
    "a processing instruction": "<w:p><?x {}?></w:p>",
}
PARTS = {
    "word/diagrams/data1.xml": (
        f"{TYPE}.drawingml.diagramData+xml",
        "diagramData",
        f'<dgm:dataModel xmlns:dgm="{DRAWING}/diagram" xmlns:a="{DRAWING}/main"><dgm:t><a:p><a:r>'
        "<a:t>{}</a:t></a:r></a:p></dgm:t></dgm:dataModel>",
    ),
    "word/charts/chart1.xml": (
        f"{TYPE}.drawingml.chart+xml",
        "chart",
        f'<c:chartSpace xmlns:c="{DRAWING}/chart"><c:strCache><c:pt idx="0"><c:v>{{}}</c:v></c:pt>'
        "</c:strCache></c:chartSpace>",
    ),
    "word/embeddings/arkusz.xlsx": (f"{TYPE}.spreadsheetml.sheet", "package", "{}"),
    "word/activeX/activeX1.bin": ("application/vnd.ms-office.activeX", "control", "{}"),
    "word/media/obraz.svg": ("image/svg+xml", "image", "<svg><text>{}</text></svg>"),
    "word/nieznana.xml": ("application/xml", "nieznana", "<a>{}</a>"),
    "word/luzem.txt": ("text/plain", "", "{}"),
    "customXml/item7.xml": ("application/xml", "", '<k xmlns="urn:k" nr="{}"/>'),
    "docProps/custom.xml": (
        f"{TYPE}.custom-properties+xml",
        "",
        f'<Properties xmlns="{OFFICE}/custom-properties" xmlns:vt="{OFFICE}/docPropsVTypes">'
        '<property name="Nr"><vt:r8>{}</vt:r8></property></Properties>',
    ),
}
SETTINGS = {
    "a variable": '<w:docVars><w:docVar w:name="k" w:val="{}"/></w:docVars>',
    "a mail merge": '<w:mailMerge><w:query w:val="{}"/></w:mailMerge>',
}
DOCX_PLACES = [*BODY, *PARTS, *SETTINGS, "the template"]


@pytest.fixture(scope="module")
def docx_copy(tmp_path_factory, anonymizer):
    """The PESEL of every place, and the text of the file before and after."""
    folder = tmp_path_factory.mktemp("docx")
    numbers = {place: _pesel(at) for at, place in enumerate(DOCX_PLACES, 1)}

    def fill(places):
        return "".join(
            template.replace("{}", f"PESEL {numbers[place]}") for place, template in places.items()
        )

    source = _docx(
        folder / "miejsca.docx",
        body=fill(BODY),
        parts={
            name: text.replace("{{", "{").replace("}}", "}").replace("{}", numbers[name])
            for name, (_, _, text) in PARTS.items()
        },
        links="".join(
            _link(f"rId9{at}", link, name.removeprefix("word/"))
            for at, (name, (_, link, _)) in enumerate(PARTS.items())
            if link
        ),
        types="".join(_type(name, kind) for name, (kind, _, _) in PARTS.items()),
        settings=fill(SETTINGS),
        app=f"<Template>PESEL {numbers['the template']}</Template>",
    )
    target = folder / "kopia.docx"
    mask_file(source, target, anonymizer)
    return numbers, archive_text(source), archive_text(target), target


@pytest.mark.parametrize("place", DOCX_PLACES)
def test_no_place_of_a_document_reaches_the_copy_unmasked(docx_copy, place):
    numbers, before, after, _ = docx_copy
    assert numbers[place] in before
    assert numbers[place] not in after


def test_a_document_masked_everywhere_still_opens(docx_copy):
    from docx import Document

    *_, target = docx_copy
    assert Document(str(target)).paragraphs
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        types = archive.read("[Content_Types].xml").decode()
        links = archive.read("word/_rels/document.xml.rels").decode()
    for gone in ("arkusz.xlsx", "activeX1.bin", "obraz.svg", "luzem.txt", "thumbnail.jpeg"):
        assert not [name for name in names if name.endswith(gone)], gone
        assert gone not in types + links


def test_an_embedded_text_file_word_shows_is_refused(tmp_path, anonymizer):
    """altChunk: Word shows it as paragraphs, so leaving it out would lose a part of the text."""
    source = _docx(
        tmp_path / "a.docx",
        body='<w:altChunk r:id="rIdA"/>',
        parts={"word/a.html": f"<p>PESEL {PESEL}</p>"},
        links=_link("rIdA", "aFChunk", "a.html"),
        types=_type("word/a.html", "text/html"),
    )
    target = tmp_path / "kopia.docx"
    with pytest.raises(MaskingUnavailableError, match="altChunk") as caught:
        mask_file(source, target, anonymizer)
    assert PESEL not in str(caught.value)
    assert not target.exists()


def test_a_part_of_an_unknown_kind_is_refused_when_the_document_uses_it(tmp_path, anonymizer):
    source = _docx(
        tmp_path / "a.docx",
        parts={"word/a.dat": PESEL},
        links=_link("rIdA", "cos", "a.dat"),
        types=_type("word/a.dat", "application/octet-stream"),
    )
    with pytest.raises(MaskingUnavailableError, match="not read here"):
        mask_file(source, tmp_path / "kopia.docx", anonymizer)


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


def test_two_parts_of_one_name_are_refused(tmp_path, anonymizer):
    """Only one of them is read; both would be written."""
    from polanon.docs import UnsupportedFileError

    source = _docx(tmp_path / "a.docx")
    with zipfile.ZipFile(source, "a") as archive:
        archive.writestr("word/Document.xml", f"<a>{PESEL}</a>")
    with pytest.raises(UnsupportedFileError, match="unreadable"):
        mask_file(source, tmp_path / "kopia.docx", anonymizer)


def test_a_date_picker_and_an_editor_s_login_do_not_stay(tmp_path, anonymizer):
    source = _docx(
        tmp_path / "a.docx",
        body='<w:sdt><w:sdtPr><w:date w:fullDate="1985-03-12T00:00:00Z"/></w:sdtPr><w:sdtContent>'
        f"<w:p>{_run('Data urodzenia: 12.03.1985')}</w:p></w:sdtContent></w:sdt>"
        '<w:p><w:permStart w:id="1" w:ed="FIRMA\\jkowalski"/><w:permEnd w:id="1"/></w:p>',
    )
    target = tmp_path / "kopia.docx"
    mask_file(source, target, anonymizer)
    text = archive_text(target)
    assert "<w:date/>" in text
    assert "1985" not in text
    assert "jkowalski" not in text


def test_a_style_named_after_a_person_loses_the_id_made_of_the_name(tmp_path, anonymizer):
    """The name is read, and of the rest of the markup, fonts, ids and colours, nothing is."""
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE

    document = Document()
    style = document.styles.add_style("Pismo Jan Kowalski", WD_STYLE_TYPE.PARAGRAPH)
    document.add_paragraph("Pan Jan Kowalski", style=style)
    document.core_properties.comments = ""
    source, target = tmp_path / "a.docx", tmp_path / "kopia.docx"
    document.save(str(source))
    result = mask_file(source, target, anonymizer)
    read = set(result.original.split("\n"))
    assert read == {"Pan Jan Kowalski", "/APA.XSL", "APA", "Pismo Jan Kowalski"}
    assert "Kowalski" not in archive_text(target)
    assert Document(str(target)).paragraphs[0].style.name == "Pismo <OSOBA_1>"


def test_leaving_the_macros_out_is_said_in_the_log(tmp_path, anonymizer, caplog):
    from openpyxl import Workbook

    source = tmp_path / "makra.xlsm"
    Workbook().save(str(source))
    mask_file(source, tmp_path / "bez.xlsm", anonymizer)
    assert not caplog.records
    _rewrite(source, parts={"xl/vbaProject.bin": PESEL})
    mask_file(source, tmp_path / "kopia.xlsm", anonymizer)
    assert ["without its macros" in record.message for record in caplog.records] == [True]
