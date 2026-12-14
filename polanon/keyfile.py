"""A mapping saved under a password: a file to keep, to back up or to move to another machine.

The mapping is the key that undoes the masking, as sensitive as the original document.
:func:`save_mapping` writes it to a file encrypted with AES-256-GCM under a key that Argon2id
derives from a password, and :func:`load_mapping` reads it back, on any machine, with the same
password::

    from polanon.keyfile import load_mapping, save_mapping

    save_mapping(result.mapping, "umowa.key", password)
    mapping = load_mapping("umowa.key", password)
    Anonymizer.restore(answer, mapping)

It needs the keyfile extra, ``pip install "polanon[keyfile]"``: the cryptography package, version
44 or newer. ``import polanon`` loads none of it, and neither does importing this module.

A key file of format 1 holds, in this order:

- ``POLANON-KEY``, 11 bytes, then the format version, one byte: 1;
- the salt for Argon2id, 16 random bytes, and the nonce for AES-GCM, 12 random bytes;
- a check of 16 bytes, which tells a wrong password from a damaged file;
- the mapping as UTF-8 JSON, encrypted, with the 16-byte tag of AES-GCM at the end.

Everything up to the nonce is the header, and AES-GCM authenticates it as associated data: a
changed byte anywhere in the header or the mapping stops the file from opening. Argon2id derives
48 bytes from the password and the salt, with 64 MiB of memory, 3 passes and 4 lanes, the second
setting RFC 9106 recommends: the first 32 are the AES-256 key, the last 16 the check. The check is
not needed to open the file. It is compared only when the file does not open, to say whether the
password was wrong or the file was damaged, so a file whose check is damaged still opens with the
right password. Each password an attacker tries against a stolen file costs that same Argon2id
run; a long passphrase is what keeps it shut, and a short one does not.

A later format with other settings will get another version number, and format 1 stays readable.
"""

from __future__ import annotations

import contextlib
import hmac
import importlib
import json
import os
import secrets
import tempfile
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

#: The first bytes of every key file.
MAGIC = b"POLANON-KEY"

#: The format :func:`save_mapping` writes, and the newest one :func:`load_mapping` reads.
VERSION = 1

_SALT_BYTES = 16
_NONCE_BYTES = 12
_KEY_BYTES = 32
_CHECK_BYTES = 16
_TAG_BYTES = 16
#: The magic, the version, the salt and the nonce: what AES-GCM authenticates as associated data.
_HEADER_BYTES = len(MAGIC) + 1 + _SALT_BYTES + _NONCE_BYTES
#: The shortest file that can hold a mapping: the header, the check and the tag.
_SHORTEST = _HEADER_BYTES + _CHECK_BYTES + _TAG_BYTES

_INSTALL = 'pip install "polanon[keyfile]"'


@dataclass(frozen=True)
class _Cost:
    """What deriving the key costs: memory in KiB, passes over it, and lanes."""

    memory_kib: int
    iterations: int
    lanes: int


#: Format 1's setting: 64 MiB, 3 passes, 4 lanes.
_ARGON2 = _Cost(memory_kib=64 * 1024, iterations=3, lanes=4)


class KeyFileError(ValueError):
    """A key file could not be opened. The message names the file, never a value or the password."""


class WrongPasswordError(KeyFileError):
    """The password is not the one the key file was saved with.

    A file whose salt was damaged reads the same way, since the right password then derives another
    key; no file format can tell the two apart.
    """


class CorruptKeyFileError(KeyFileError):
    """The file is no key file, is cut short, or was changed after it was saved."""


class UnsupportedKeyFileError(KeyFileError):
    """The key file is in a format this polanon cannot read, one a newer polanon wrote."""


def save_mapping(
    mapping: Mapping[str, str], path: str | os.PathLike[str], password: str | bytes
) -> None:
    """Save a mapping to a file, encrypted under a password.

    The file is written whole or not at all: a new file takes the place of an existing one only
    once everything is on disk, so a failed save leaves the old key file as it was. It is readable
    by its owner only where the operating system allows.

    Args:
        mapping: token -> original value, such as ``result.mapping`` or ``turn.mapping``.
        path: where to write the file.
        password: the password, as text or bytes. Text is normalised to NFC first, so the same
            password typed with its Polish letters composed or decomposed opens the file.

    Raises:
        ModuleNotFoundError: when the keyfile extra, the cryptography package, is not installed.
        TypeError: when the mapping holds anything but text tokens and text values.
        ValueError: for an empty password.
        OSError: when the file cannot be written.
    """
    plaintext = _serialised(mapping)
    secret = _password_bytes(password)
    _require_cryptography()
    _write_whole(Path(path), _sealed(plaintext, secret))


def load_mapping(path: str | os.PathLike[str], password: str | bytes) -> dict[str, str]:
    """Read a mapping that :func:`save_mapping` saved.

    Args:
        path: the key file.
        password: the password it was saved with, as text or bytes.

    Returns:
        token -> original value, in the order it was saved.

    Raises:
        ModuleNotFoundError: when the keyfile extra, the cryptography package, is not installed.
        WrongPasswordError: when the password is not the one the file was saved with.
        CorruptKeyFileError: when the file is no key file, is cut short or was changed.
        UnsupportedKeyFileError: when a newer polanon wrote the file in a format this one does not
            know.
        ValueError: for an empty password. Every error above is a ValueError too.
        OSError: when the file cannot be read.
    """
    secret = _password_bytes(password)
    _require_cryptography()
    return _opened(Path(path).read_bytes(), secret, os.fspath(path))


def _require_cryptography() -> None:
    """Fail with the command that fixes it, before anything is derived, written or read."""
    try:
        importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
        importlib.import_module("cryptography.hazmat.primitives.kdf.argon2")
    except ImportError as exc:
        raise ModuleNotFoundError(
            f"the key file needs cryptography 44 or newer: {_INSTALL}", name="cryptography"
        ) from exc


def _serialised(mapping: Mapping[str, str]) -> bytes:
    """The mapping as compact UTF-8 JSON, the Polish letters as they are."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"save_mapping takes a mapping of tokens, not {type(mapping).__name__}")
    for token, value in mapping.items():
        if not isinstance(token, str) or not isinstance(value, str):
            # The pair itself stays out of the message: it may be an original value.
            raise TypeError("a mapping holds text tokens and text values only")
    return json.dumps(dict(mapping), ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _password_bytes(password: str | bytes) -> bytes:
    """The password as bytes: text in NFC, encoded as UTF-8."""
    if isinstance(password, str):
        secret = unicodedata.normalize("NFC", password).encode("utf-8")
    elif isinstance(password, bytes):
        secret = password
    else:
        raise TypeError(f"the password is text or bytes, not {type(password).__name__}")
    if not secret:
        raise ValueError("the password is empty")
    return secret


def _derived(secret: bytes, salt: bytes) -> tuple[bytes, bytes]:
    """The AES-256 key and the check that Argon2id derives from the password and the salt."""
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    derived: bytes = Argon2id(
        salt=salt,
        length=_KEY_BYTES + _CHECK_BYTES,
        iterations=_ARGON2.iterations,
        lanes=_ARGON2.lanes,
        memory_cost=_ARGON2.memory_kib,
    ).derive(secret)
    return derived[:_KEY_BYTES], derived[_KEY_BYTES:]


def _sealed(plaintext: bytes, secret: bytes) -> bytes:
    """A whole key file of format 1, with a new salt and a new nonce."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    salt = secrets.token_bytes(_SALT_BYTES)
    nonce = secrets.token_bytes(_NONCE_BYTES)
    header = MAGIC + bytes([VERSION]) + salt + nonce
    key, check = _derived(secret, salt)
    sealed: bytes = AESGCM(key).encrypt(nonce, plaintext, header)
    return header + check + sealed


def _opened(data: bytes, secret: bytes, name: str) -> dict[str, str]:
    """The mapping in a key file's bytes; `name` is the file, for the messages."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if not data.startswith(MAGIC):
        raise CorruptKeyFileError(f"{name} is not a polanon key file")
    version = data[len(MAGIC)] if len(data) > len(MAGIC) else None
    if version is not None and version > VERSION:
        raise UnsupportedKeyFileError(
            f"{name} is a key file of format {version}, which a newer polanon wrote; this one "
            f"reads format {VERSION}: upgrade polanon to open it"
        )
    if len(data) < _SHORTEST:
        raise CorruptKeyFileError(f"{name} is cut short: a key file has at least {_SHORTEST} bytes")
    if version != VERSION:
        raise CorruptKeyFileError(f"{name} is damaged: its format byte is {version}")
    header = data[:_HEADER_BYTES]
    salt = header[len(MAGIC) + 1 : len(MAGIC) + 1 + _SALT_BYTES]
    nonce = header[-_NONCE_BYTES:]
    stored_check = data[_HEADER_BYTES : _HEADER_BYTES + _CHECK_BYTES]
    key, check = _derived(secret, salt)
    try:
        plaintext: bytes = AESGCM(key).decrypt(nonce, data[_HEADER_BYTES + _CHECK_BYTES :], header)
    except InvalidTag:
        if not hmac.compare_digest(check, stored_check):
            raise WrongPasswordError(f"the password does not open {name}") from None
        raise CorruptKeyFileError(
            f"{name} is damaged: the password is right, but the file was cut short or changed "
            "after it was saved"
        ) from None
    return _mapping_in(plaintext, name)


def _mapping_in(plaintext: bytes, name: str) -> dict[str, str]:
    """The mapping a key file opened to; anything else is a file this module did not write."""
    try:
        mapping = json.loads(plaintext.decode("utf-8"))
    except ValueError:
        mapping = None
    if not isinstance(mapping, dict) or not all(
        isinstance(token, str) and isinstance(value, str) for token, value in mapping.items()
    ):
        raise CorruptKeyFileError(f"{name} opens, but holds no mapping")
    return mapping


def _write_whole(path: Path, data: bytes) -> None:
    """Write `data` to `path` in one step, readable by its owner only where the OS allows.

    The bytes go to a new file beside `path` first, created for its owner alone, and that file
    then takes the place of `path`: a crash or a full disk leaves either the old file or the new
    one, never half of either.
    """
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with open(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
