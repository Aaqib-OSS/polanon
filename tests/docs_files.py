"""Documents the polanon.docs tests build for themselves, with invented data only."""

import io
import zipfile
from pathlib import Path


def pdf_with_text(path: Path, text: str) -> None:
    """Write a minimal one-page PDF whose content stream draws `text`.

    Built by hand rather than with a library, because pypdf reads PDFs and the writers that create
    them are not dependencies of this project.
    """
    body = io.BytesIO()
    offsets: dict[int, int] = {}
    content = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("latin-1")

    def obj(number: int, payload: bytes) -> None:
        offsets[number] = body.tell()
        body.write(f"{number} 0 obj\n".encode())
        body.write(payload)
        body.write(b"\nendobj\n")

    body.write(b"%PDF-1.4\n")
    obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    obj(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    obj(
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
    )
    obj(4, b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    obj(5, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    start_xref = body.tell()
    body.write(b"xref\n0 6\n0000000000 65535 f \n")
    for number in range(1, 6):
        body.write(f"{offsets[number]:010d} 00000 n \n".encode())
    body.write(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n")
    body.write(f"{start_xref}\n%%EOF\n".encode())
    path.write_bytes(body.getvalue())


def with_member(path: Path, name: str, size: int) -> None:
    """Add `size` zero bytes as a member of an archive; zeros compress to almost nothing."""
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, b"\0" * size)


def archive_text(path: Path) -> str:
    """Every member of an Office file, decoded as far as it is text: what unzipping it shows."""
    with zipfile.ZipFile(path) as archive:
        return "\n".join(
            archive.read(name).decode("utf-8", errors="replace") for name in archive.namelist()
        )


def workbook_of(path: Path, rows: str, *, strings: str = "", after: str = "") -> None:
    """Write a workbook whose one sheet holds this XML: its rows, and what follows them."""
    from openpyxl import Workbook

    workbook = Workbook()
    workbook.active["A1"] = "x"
    workbook.save(str(path))
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    parts = {
        "xl/worksheets/sheet1.xml": (
            f'<worksheet xmlns="{main}"><sheetData>{rows}</sheetData>{after}</worksheet>'
        ),
        "xl/sharedStrings.xml": f'<sst xmlns="{main}">{strings or "<si><t>x</t></si>"}</sst>',
    }
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            if name == "[Content_Types].xml" and b"sharedStrings" not in data:
                kind = (
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"
                )
                part = f'<Override PartName="/xl/sharedStrings.xml" ContentType="{kind}"/></Types>'
                data = data.replace(b"</Types>", part.encode())
            archive.writestr(name, parts.pop(name, data))
        for name, text in parts.items():
            archive.writestr(name, text)
