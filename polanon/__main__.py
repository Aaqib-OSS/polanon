"""Command line for the anonymizer.

Text comes from the arguments, a file or standard input. The masked text goes to stdout and the
token mapping to stderr, or to a file with --mapping, so a pipeline can keep the two apart:

    polanon "Jan Kowalski, PESEL 50810112354"
    polanon --file umowa.txt --ner --mapping mapping.json > masked.txt
    polanon --restore --mapping mapping.json --file answer.txt

A PDF, DOCX or XLSX file, and a scan with OCR, is read as text too, with the docs extra. With --out
a masked copy of the file is written in its own format instead, and with several --file the copies
go to the directory --out names, masked with one mapping:

    polanon --file umowa.docx --out umowa-zamaskowana.docx --mapping mapping.json
    polanon --file umowa.docx --file aneks.pdf --out zamaskowane --mapping mapping.json

With --restore it puts the originals back into masked text, such as a model's answer. With --json
it writes one JSON object to stdout instead: the text, and the mapping unless --mapping takes it.

The mapping is what makes the masking reversible, so treat it the way you would treat the original
document.
"""

import argparse
import codecs
import contextlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TextIO

from polanon import Anonymizer, __version__, default_guards
from polanon.docs import (
    IMAGE_TOO_LARGE,
    MASKABLE_SUFFIXES,
    OCR_UNAVAILABLE,
    UNPACKS_TOO_LARGE,
    UNREADABLE,
    UNSUPPORTED,
    UnsupportedFileError,
    extract_text,
    mask_file,
    mask_files,
    masked_name,
)
from polanon.docs.extract import IMAGE_SUFFIXES
from polanon.types import MaskingUnavailableError

DESCRIPTION = (
    "Mask personal data in text before it goes to an LLM; the mapping goes to stderr. With "
    "--restore, put the originals back into masked text."
)

#: Exit status when a piece the input needs is not installed: spaCy for --ner, the docs extra for
#: a PDF, DOCX or XLSX file, OCR for a scan.
MISSING_MODEL = 3

#: Files read as documents rather than as text, with the docs extra or OCR.
_DOCUMENTS = frozenset({".pdf", ".docx", ".xlsx", ".xlsm"}) | IMAGE_SUFFIXES

#: Why a file could not be read or masked, as the command says it.
_FILE_PROBLEMS = {
    UNSUPPORTED: "polanon masks "
    + ", ".join(sorted(MASKABLE_SUFFIXES))
    + " files; save it as one of them",
    UNREADABLE: "the file is damaged, protected with a password, or not what its name says",
    OCR_UNAVAILABLE: 'it is a scan, and OCR is not installed: pip install "polanon[ocr]", and '
    "tesseract with its Polish language data",
    UNPACKS_TOO_LARGE: "it unpacks to more than polanon reads",
    IMAGE_TOO_LARGE: "its picture has more pixels than OCR reads",
}

# Longer byte order marks first: the UTF-32 LE mark starts with the UTF-16 LE one.
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class UndecodableInputError(ValueError):
    """The input bytes are not text in an encoding polanon can tell apart for certain."""


def main(argv: Sequence[str] | None = None) -> int:
    """Anonymize text from the command line, a file or standard input, or restore masked text.

    Returns:
        0 on success, 2 when there was no text or it could not be read or decoded, or the mapping
        could not be written or read, or a file could not be masked, 3 when --ner is given without
        spaCy, or a file needs the docs extra or OCR that is not installed.
    """
    parser = argparse.ArgumentParser(prog="polanon", description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"polanon {__version__}")
    parser.add_argument("text", nargs="*", help="text to mask; omit to read standard input")
    parser.add_argument(
        "--file",
        metavar="PATH",
        action="append",
        help="read the text from this file: UTF-8, UTF-16 or cp1250, told apart by its bytes; a "
        "PDF, DOCX or XLSX file needs the docs extra, a scan OCR as well. Give it again for "
        "several files, with --out",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="write a masked copy of the --file there, in its own format (a PDF or a scan as "
        ".txt or .docx), and print where; with several --file, the directory for their copies, "
        "all masked with one mapping",
    )
    parser.add_argument(
        "--mapping",
        metavar="PATH",
        help="write the mapping to this file as UTF-8 JSON instead of to stderr; with --restore, "
        "read it from there",
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="put the originals back into masked text, such as a model's answer, with the mapping "
        "from --mapping",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write one JSON object to stdout: the text, and the mapping unless --mapping takes it",
    )
    parser.add_argument(
        "--ner", action="store_true", help="also load the spaCy model for names and places"
    )
    parser.add_argument(
        "--spacy-model",
        default="pl_core_news_md",
        help="spaCy model to load with --ner (default: %(default)s)",
    )
    parser.add_argument(
        "--paranoid",
        action="store_true",
        help="with --ner, mask every name the model finds, also in English prose and code",
    )
    args = parser.parse_args(argv)
    files: list[str] = args.file or []
    if files and args.text:
        parser.error("--file cannot be combined with text arguments")
    if args.paranoid and not args.ner:
        parser.error("--paranoid needs --ner: it sets what the spaCy model may leave out")
    if args.restore and args.mapping is None:
        parser.error("--restore needs --mapping: the file the masking wrote the mapping to")
    if args.restore and args.ner:
        parser.error("--restore finds nothing, so it takes no --ner or --paranoid")
    if args.restore and args.out is not None:
        parser.error("--restore writes the text to stdout, so it takes no --out")
    if args.out is not None and not files:
        parser.error("--out writes masked copies of files: name them with --file")
    if len(files) > 1 and args.out is None:
        parser.error("several --file need --out: the directory to write their masked copies to")

    _write_utf8(sys.stdout)
    _write_utf8(sys.stderr)
    if args.out is not None:
        masker = _anonymizer(args)
        return MISSING_MODEL if masker is None else _mask_files(files, args.out, masker, args)
    source = files[0] if files else None
    try:
        text = _read_input(source, args.text)
    except OSError as exc:
        print(f"polanon: cannot read {source}: {_reason(exc)}", file=sys.stderr)
        return 2
    except UndecodableInputError as exc:
        print(f"polanon: {exc}; save the text as UTF-8 and try again", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"polanon: {exc}", file=sys.stderr)
        return MISSING_MODEL
    except UnsupportedFileError as exc:
        return _file_problem(exc, "read")
    if not text.strip():
        print(
            f"nothing to {'restore' if args.restore else 'mask'}: pass text as arguments, with "
            "--file or on standard input",
            file=sys.stderr,
        )
        return 2
    if args.restore:
        return _restore(text, args.mapping, as_json=args.json)
    anonymizer = _anonymizer(args)
    if anonymizer is None:
        return MISSING_MODEL

    result = anonymizer.anonymize_sync(text)
    if args.mapping is None:
        if args.json:
            print(_object({"text": result.anonymized, "mapping": result.mapping}))
            return 0
        # Flushed, so in one terminal the masked text comes before the unbuffered mapping.
        print(result.anonymized, flush=True)
        print(json.dumps(result.mapping, ensure_ascii=False, indent=2), file=sys.stderr)
        return 0
    # The mapping first: masked text that cannot be restored is of no use to anyone.
    try:
        _write_mapping(args.mapping, result.mapping)
    except OSError as exc:
        print(f"polanon: cannot write {args.mapping}: {_reason(exc)}", file=sys.stderr)
        return 2
    print(_object({"text": result.anonymized}) if args.json else result.anonymized)
    return 0


def _anonymizer(args: argparse.Namespace) -> Anonymizer | None:
    """The anonymizer the options ask for, or None once it has said what to install."""
    try:
        guards = default_guards(
            with_ner=args.ner,
            spacy_model=args.spacy_model,
            mode="paranoid" if args.paranoid else "normal",
        )
    except ModuleNotFoundError as exc:
        print(f"polanon: {exc}", file=sys.stderr)
        return None
    return Anonymizer(guards)


def _mask_files(
    files: Sequence[str], out: str, anonymizer: Anonymizer, args: argparse.Namespace
) -> int:
    """Write masked copies of the files with one mapping, and print where each one went.

    One file goes to the path --out names, or into it when it is a directory; several go into
    the directory, which is made when it is missing.
    """
    sources = [Path(name) for name in files]
    target = Path(out)
    into_directory = len(sources) > 1 or target.is_dir() or out.endswith(("/", "\\"))
    try:
        if into_directory:
            mapping = mask_files(sources, target, anonymizer)
            written = [target / masked_name(source) for source in sources]
        else:
            mapping = mask_file(sources[0], target, anonymizer).mapping
            written = [target]
    except ModuleNotFoundError as exc:
        print(f"polanon: {exc}", file=sys.stderr)
        return MISSING_MODEL
    except UnsupportedFileError as exc:
        return _file_problem(exc, "mask")
    except OSError as exc:
        name = str(exc.filename or out)
        doing = "read" if name in {str(source) for source in sources} else "write"
        print(f"polanon: cannot {doing} {name}: {_reason(exc)}", file=sys.stderr)
        return 2
    except (ValueError, MaskingUnavailableError) as exc:
        print(f"polanon: {exc}", file=sys.stderr)
        return 2
    names = [str(path) for path in written]
    if args.mapping is not None:
        try:
            _write_mapping(args.mapping, mapping)
        except OSError as exc:
            print(f"polanon: cannot write {args.mapping}: {_reason(exc)}", file=sys.stderr)
            return 2
        print(_object({"files": names}) if args.json else "\n".join(names))
        return 0
    if args.json:
        print(_object({"files": names, "mapping": mapping}))
        return 0
    print("\n".join(names), flush=True)
    print(json.dumps(mapping, ensure_ascii=False, indent=2), file=sys.stderr)
    return 0


def _file_problem(exc: UnsupportedFileError, doing: str) -> int:
    """Say why a file could not be read or masked; OCR that is not installed is a missing piece."""
    which = exc.filename or "the file"
    print(
        f"polanon: cannot {doing} {which}: {_FILE_PROBLEMS.get(exc.reason, exc.reason)}",
        file=sys.stderr,
    )
    return MISSING_MODEL if exc.reason == OCR_UNAVAILABLE else 2


def _restore(text: str, path: str, *, as_json: bool) -> int:
    """Put the originals back into masked text, with the mapping from `path`."""
    try:
        mapping = _read_mapping(path)
    except OSError as exc:
        print(f"polanon: cannot read {path}: {_reason(exc)}", file=sys.stderr)
        return 2
    except (ValueError, UndecodableInputError):
        # What the file holds stays out of the message: it may be the originals.
        print(
            f"polanon: {path} is not a mapping: a JSON object of tokens and the text each stands "
            "for, as --mapping writes it",
            file=sys.stderr,
        )
        return 2
    restored = Anonymizer.restore(text, mapping)
    print(_object({"text": restored}) if as_json else restored)
    return 0


def _read_mapping(path: str) -> dict[str, str]:
    """Read a mapping --mapping wrote: a JSON object of strings, whatever the file's encoding.

    Raises:
        ValueError: for a file that is not such an object.
    """
    mapping = json.loads(_decode(Path(path).read_bytes()))
    if not isinstance(mapping, dict) or not all(
        isinstance(token, str) and isinstance(value, str) for token, value in mapping.items()
    ):
        raise ValueError("not a mapping")
    return mapping


def _object(fields: Mapping[str, object]) -> str:
    """One JSON object on one line, Polish letters as they are."""
    return json.dumps(fields, ensure_ascii=False)


def _read_input(path: str | None, words: Sequence[str]) -> str:
    """Return the text to mask from the file, the arguments or standard input, in that order.

    A PDF, DOCX or XLSX file, or a picture, is read as a document, whole.
    """
    if path is not None:
        if Path(path).suffix.lower() in _DOCUMENTS:
            return extract_text(path, max_chars=None)
        return _decode(Path(path).read_bytes())
    if words:
        return " ".join(words)
    return _read_stdin()


def _read_stdin() -> str:
    """Read standard input from its bytes, whatever the console's code page.

    Windows decodes piped input with the ANSI code page, so "Wiśniewski" arrived garbled, no guard
    recognised it, and it went out unmasked.
    """
    if sys.stdin is None:  # started without a standard input handle, e.g. by a task runner
        return ""
    stream = getattr(sys.stdin, "buffer", None)
    if stream is None:
        return sys.stdin.read()
    return _decode(stream.read())


def _decode(raw: bytes) -> str:
    """Decode a file or a pipe, and refuse bytes whose encoding cannot be told for certain.

    A byte order mark decides first. Without one, bytes with many NULs are UTF-16, as Windows
    PowerShell 5.1 writes with ``>``. Otherwise each line is UTF-8 or else cp1250, so one line from
    older Polish software does not turn a whole UTF-8 document into mojibake. Guessing wrong would
    hide every name and number from the guards and send them out unmasked, so whatever is still in
    doubt is refused.

    Raises:
        UndecodableInputError: The bytes are not text in any of those encodings.
    """
    text = _decode_unicode(raw)
    if text is None:
        text = "".join(_decode_line(line) for line in raw.splitlines(keepends=True))
    if "\x00" in text:
        raise UndecodableInputError("the input holds NUL characters and does not look like text")
    return text


def _decode_unicode(raw: bytes) -> str | None:
    """Decode bytes that carry a byte order mark or look like UTF-16; None for anything else."""
    for mark, encoding in _BYTE_ORDER_MARKS:
        if raw.startswith(mark):
            return _strict(raw, encoding)
    nuls = raw.count(b"\x00")
    if not nuls or nuls * 4 < len(raw):
        return None
    # Latin text in UTF-16 has a NUL in every other byte: the odd ones in little-endian order.
    little = raw[1::2].count(b"\x00") >= raw[0::2].count(b"\x00")
    return _strict(raw, "utf-16-le" if little else "utf-16-be")


def _decode_line(line: bytes) -> str:
    for encoding in ("utf-8", "cp1250"):
        try:
            return line.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UndecodableInputError("the input is neither UTF-8 nor cp1250 text")


def _strict(raw: bytes, encoding: str) -> str:
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError:
        raise UndecodableInputError(f"the input is not valid {encoding.upper()} text") from None


def _write_mapping(path: str, mapping: Mapping[str, str]) -> None:
    """Write the mapping as UTF-8 JSON, readable by its owner only where the OS allows.

    A file that already exists is narrowed to its owner too before anything is written to it:
    the mode given to `os.open` applies only to a file it creates, and one left at 0644 by an
    earlier run let anyone on the machine read the originals.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    if hasattr(os, "fchmod"):
        with contextlib.suppress(OSError):  # not the file's owner: it keeps what its owner set
            os.fchmod(descriptor, 0o600)
    with open(descriptor, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(mapping, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _reason(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def _write_utf8(stream: TextIO | None) -> None:
    """Write UTF-8 even where the console would not, and leave line endings as they came.

    The mapping must stay valid JSON, and on Windows text mode turned the CRLF of a document into
    CR CR LF.
    """
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
