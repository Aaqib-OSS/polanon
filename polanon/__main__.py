"""Command line for the anonymizer.

Text comes from the arguments, a file or standard input. The masked text goes to stdout and the
token mapping to stderr, or to a file with --mapping, so a pipeline can keep the two apart:

    polanon "Jan Kowalski, PESEL 50810112354"
    polanon --file umowa.txt --ner --mapping mapping.json > masked.txt
    polanon --restore --mapping mapping.json --file answer.txt

With --restore it puts the originals back into masked text, such as a model's answer. With --json
it writes one JSON object to stdout instead: the text, and the mapping unless --mapping takes it.

The mapping is what makes the masking reversible, so treat it the way you would treat the original
document. --save-key keeps it in a file encrypted under a password instead, and --report writes
what was replaced, for the records; the report holds the originals:

    polanon --file umowa.txt --save-key umowa.key --report umowa.csv > masked.txt
"""

import argparse
import codecs
import contextlib
import getpass
import json
import os
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO

from polanon import Anonymizer, __version__, default_guards
from polanon.keyfile import _require_cryptography, save_mapping
from polanon.report import ReplacementReport, replacement_report

DESCRIPTION = (
    "Mask personal data in text before it goes to an LLM; the mapping goes to stderr. With "
    "--restore, put the originals back into masked text."
)

#: Exit status when something asked for is not installed: the language model for --ner, or the
#: cryptography package for --save-key.
MISSING_MODEL = 3

#: The environment variable --save-key takes the password from; without it, the password is asked
#: for at the terminal. Never an argument: other users of the machine can read those.
PASSWORD_VARIABLE = "POLANON_KEY_PASSWORD"  # noqa: S105 - a variable's name, not a password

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


class _NoPasswordError(Exception):
    """No password could be had for --save-key; the message says why."""


def main(argv: Sequence[str] | None = None) -> int:
    """Anonymize text from the command line, a file or standard input, or restore masked text.

    Returns:
        0 on success, 2 when there was no text or it could not be read or decoded, the mapping, the
        key file or the report could not be written, the mapping could not be read, or there was
        no password for --save-key, 3 when --ner is given without spaCy or --save-key without the
        cryptography package.
    """
    parser = argparse.ArgumentParser(prog="polanon", description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"polanon {__version__}")
    parser.add_argument("text", nargs="*", help="text to mask; omit to read standard input")
    parser.add_argument(
        "--file",
        metavar="PATH",
        help="read the text from this file: UTF-8, UTF-16 or cp1250, told apart by its bytes",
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
        "--save-key",
        metavar="PATH",
        help="write the mapping to this file instead of to stderr, encrypted under a password from "
        f"the {PASSWORD_VARIABLE} environment variable or asked for at the terminal; needs "
        'pip install "polanon[keyfile]"',
    )
    parser.add_argument(
        "--report",
        metavar="PATH",
        help="also write what was replaced to this file: each token, its type, the original and "
        "how many times the masked text holds it; CSV, or JSON for a name ending in .json. It "
        "holds the originals: keep it as safe as the mapping",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write one JSON object to stdout: the text, and the mapping unless --mapping or "
        "--save-key takes it",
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
    if args.file is not None and args.text:
        parser.error("--file cannot be combined with text arguments")
    if args.paranoid and not args.ner:
        parser.error("--paranoid needs --ner: it sets what the spaCy model may leave out")
    if args.restore and args.mapping is None:
        parser.error("--restore needs --mapping: the file the masking wrote the mapping to")
    if args.restore and args.ner:
        parser.error("--restore finds nothing, so it takes no --ner or --paranoid")
    if args.restore and args.save_key is not None:
        parser.error("--save-key writes a mapping when masking; --restore reads one from --mapping")

    _write_utf8(sys.stdout)
    _write_utf8(sys.stderr)
    try:
        text = _read_input(args.file, args.text)
    except OSError as exc:
        print(f"polanon: cannot read {args.file}: {_reason(exc)}", file=sys.stderr)
        return 2
    except UndecodableInputError as exc:
        print(f"polanon: {exc}; save the text as UTF-8 and try again", file=sys.stderr)
        return 2
    if not text.strip():
        print(
            f"nothing to {'restore' if args.restore else 'mask'}: pass text as arguments, with "
            "--file or on standard input",
            file=sys.stderr,
        )
        return 2
    if args.restore:
        return _restore(text, args.mapping, as_json=args.json, report=args.report)
    password = ""
    if args.save_key is not None:
        # Before the password is asked for, and before anything is masked.
        try:
            _require_cryptography()
        except ModuleNotFoundError as exc:
            print(f"polanon: {exc}", file=sys.stderr)
            return MISSING_MODEL
        try:
            password = _key_password()
        except _NoPasswordError as exc:
            print(f"polanon: {exc}", file=sys.stderr)
            return 2
    try:
        guards = default_guards(
            with_ner=args.ner,
            spacy_model=args.spacy_model,
            mode="paranoid" if args.paranoid else "normal",
        )
    except ModuleNotFoundError as exc:
        print(f"polanon: {exc}", file=sys.stderr)
        return MISSING_MODEL

    result = Anonymizer(guards).anonymize_sync(text)
    # The files first: masked text that cannot be restored is of no use to anyone.
    if args.save_key is not None and not _written(
        args.save_key, lambda path: save_mapping(result.mapping, path, password)
    ):
        return 2
    if args.mapping is not None and not _written(
        args.mapping, lambda path: _write_mapping(path, result.mapping)
    ):
        return 2
    if args.report is not None and not _written(
        args.report, lambda path: _write_report(path, replacement_report(result))
    ):
        return 2
    if args.mapping is None and args.save_key is None:
        if args.json:
            print(_object({"text": result.anonymized, "mapping": result.mapping}))
            return 0
        # Flushed, so in one terminal the masked text comes before the unbuffered mapping.
        print(result.anonymized, flush=True)
        print(json.dumps(result.mapping, ensure_ascii=False, indent=2), file=sys.stderr)
        return 0
    print(_object({"text": result.anonymized}) if args.json else result.anonymized)
    return 0


def _restore(text: str, path: str, *, as_json: bool, report: str | None) -> int:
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
    # The tokens counted are those of the masked text, such as the model's answer.
    if report is not None and not _written(
        report, lambda target: _write_report(target, replacement_report(mapping, text))
    ):
        return 2
    print(_object({"text": restored}) if as_json else restored)
    return 0


def _key_password() -> str:
    """The password for --save-key: from the environment, or typed twice at the terminal.

    It is never read from standard input, where it would show as it is typed and where the text
    to mask may have come from.

    Raises:
        _NoPasswordError: with no terminal to ask at, an empty password, or two that differ.
    """
    password = os.environ.get(PASSWORD_VARIABLE, "")
    if password:
        return password
    no_terminal = f"no terminal to ask for the key file's password: set {PASSWORD_VARIABLE}"
    if not _console_attached():
        raise _NoPasswordError(no_terminal)
    with warnings.catch_warnings():
        # Without a terminal getpass warns and reads standard input instead; the warning stops it.
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            password = getpass.getpass("Password for the key file: ")
            again = getpass.getpass("The same password again: ")
        except (EOFError, getpass.GetPassWarning):
            raise _NoPasswordError(no_terminal) from None
    if not password:
        raise _NoPasswordError("the key file's password is empty")
    if password != again:
        raise _NoPasswordError("the two passwords differ; nothing was masked or written")
    return password


def _console_attached() -> bool:
    """Whether a person can be asked for a password at a terminal.

    On Windows getpass reads the console whatever standard input is, and with nobody at it, as in
    a scheduled task, a CI job or a script that captures the output, it waits for ever. A standard
    stream that is a console is the sign of somebody in front of it; isatty() is no such sign there,
    since it takes NUL for a terminal. Elsewhere getpass opens the terminal itself and warns when
    there is none.
    """
    attached = True
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        mode = ctypes.c_ulong()
        # STD_INPUT_HANDLE, STD_OUTPUT_HANDLE and STD_ERROR_HANDLE.
        attached = any(
            kernel32.GetConsoleMode(kernel32.GetStdHandle(handle), ctypes.byref(mode))
            for handle in (-10, -11, -12)
        )
    return attached


def _written(path: str, write: Callable[[str], None]) -> bool:
    """Write a file with `write`; when that fails, say so on stderr and return False."""
    try:
        write(path)
    except OSError as exc:
        print(f"polanon: cannot write {path}: {_reason(exc)}", file=sys.stderr)
        return False
    return True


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
    """Return the text to mask from the file, the arguments or standard input, in that order."""
    if path is not None:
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
    """Write the mapping as UTF-8 JSON, readable by its owner only where the OS allows."""
    _write_private(path, json.dumps(mapping, ensure_ascii=False, indent=2) + "\n")


def _write_report(path: str, report: ReplacementReport) -> None:
    """Write the report as JSON for a name ending in .json, as CSV for any other.

    The CSV starts with a byte order mark, which Excel needs to read its Polish letters as UTF-8.
    Like the mapping, the report holds the originals, so it is readable by its owner only.
    """
    if Path(path).suffix.lower() == ".json":
        _write_private(path, report.to_json() + "\n")
    else:
        _write_private(path, report.to_csv(), encoding="utf-8-sig")


def _write_private(path: str, text: str, *, encoding: str = "utf-8") -> None:
    r"""Write text readable by its owner only where the OS allows, lines ending in "\n".

    A file that already exists is narrowed to its owner too before anything is written to it:
    the mode given to `os.open` applies only to a file it creates, and one left at 0644 by an
    earlier run let anyone on the machine read the originals.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    if hasattr(os, "fchmod"):
        with contextlib.suppress(OSError):  # not the file's owner: it keeps what its owner set
            os.fchmod(descriptor, 0o600)
    with open(descriptor, "w", encoding=encoding, newline="\n") as handle:
        handle.write(text)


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
