"""The last check before a call leaves: does any value the mapping hides still go out?

It is independent of how the payload was masked, so an application that builds its own payloads,
replays history or adds attachments can run it on exactly what it is about to send. The gateway
runs it on every request.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from polanon._json import json_container
from polanon._matching import SHORT_NUMBER, type_of
from polanon.pipeline import known_values_in
from polanon.types import MaskingUnavailableError

#: Fields whose value names something in the API or in code rather than saying anything: an id, a
#: type, a role, a model, a tool's name, the parameters a tool requires. The masking leaves them
#: as they are, and so does the check.
_NAMING_FIELDS = frozenset(
    {
        "id",
        "tool_call_id",
        "call_id",
        "item_id",
        "type",
        "role",
        "model",
        "object",
        "name",
        "required",
    }
)
#: A name from code: one word of letters, digits and ``_ . : / -``, with no space.
_CODE_NAME = re.compile(r"[\w.:/-]+")


#: A value that is one number and nothing else, in any grouping: "+48 601 234 567", "PL61 1090 ...".
_ONE_NUMBER = re.compile(r"\(?(?:PL|\+)?\s?\d[\d\s().\-/\u2013]*")


def known_numbers(mapping: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """The values of a mapping that JSON may keep as a number: its digits -> the token and value.

    A Polish phone number is known with and without its 48, and any number without the zeros in
    front, which a number loses. One shorter than :data:`~polanon._matching.SHORT_NUMBER` digits
    is left out: a PIN of 4321 says nothing about a count of 4321.
    """
    found: dict[str, tuple[str, str]] = {}
    for token, value in mapping.items():
        if value == token or not _ONE_NUMBER.fullmatch(value):
            continue
        digits = "".join(char for char in value if char.isdigit())
        forms = [digits, digits.lstrip("0")]
        if type_of(token) == "PHONE":
            national = digits.removeprefix("00")
            if len(national) == 11:
                national = national.removeprefix("48")
            forms += [national, f"48{national}"]
        for form in forms:
            if len(form) >= SHORT_NUMBER:
                found.setdefault(form, (token, value))
    return found


def digits_of(number: float) -> str | None:
    """The digits of a whole number, or None for a fraction, a negative one and a boolean.

    A column of numbers with a gap in it comes from pandas as floats, 601234567.0.

    Raises:
        MaskingUnavailableError: for a number longer than Python writes out, 4300 digits unless
            :func:`sys.set_int_max_str_digits` says otherwise: nothing can read what it holds.
    """
    if isinstance(number, bool) or number < 0:
        return None
    if isinstance(number, float) and not (number.is_integer() and number < 2**53):
        return None
    try:
        return str(int(number))
    except ValueError:
        raise MaskingUnavailableError(
            "a number with too many digits to be read was not checked, so it may not be sent"
        ) from None


def leaked_tokens(payload: Any, mapping: Mapping[str, str]) -> list[str]:
    """Return the tokens whose original value would still go out in `payload`.

    The last check before a call leaves the machine, independent of how the payload was masked:
    every text of the payload, whatever field it sits in, is searched for every value of the
    mapping by the rules the masking itself follows, so a short number inside a date or a short
    surname inside a longer word does not count, as it would not be masked either. Only tokens
    are returned, never values, so the result may be logged.

    It reads the payload as the masking does. A text that is a JSON object or array, such as a
    tool's arguments or result, is searched value by value. Names from code are left alone, as
    the masking leaves them: a key written as a field name, ``tool_call_id`` or ``attributes``,
    and an id, a type, a role, a model or a tool's name written without spaces, such as
    ``call_00_Ab3`` or ``reasoning.text``. A key with a space in it, ``"Jan Kowalski"``, is a text
    and is searched. A number is compared whole with the values that are numbers.

    Args:
        payload: what is about to be sent: a text, or a JSON-like value such as a request body.
        mapping: token -> original value, the whole mapping the payload was masked with.

    Returns:
        The leaked tokens, sorted; an empty list when nothing leaks. A part of a value left on its
        own, "Kowalski" of "Jan Kowalski", is reported as the token of the value, and so is a number
        written without its +48, its PL or the zeros in front of a PESEL.

    Raises:
        MaskingUnavailableError: for a payload nested too deeply to be read, or with a number too
            long to be, which nothing checked.
    """
    try:
        return _leaked(payload, mapping)
    except RecursionError:
        raise MaskingUnavailableError(
            "the payload is nested too deeply to be checked, so it may not be sent"
        ) from None


def _leaked(payload: Any, mapping: Mapping[str, str]) -> list[str]:
    values = {token: value for token, value in mapping.items() if value != token}
    if not values:
        return []
    # A placeholder the caller typed stands for itself and shelters nothing, so a value written
    # inside it, a password typed as "<ADMIN_2024>", is found; the masking reads it so too.
    # Left out of the mapping, it read as a token of another conversation and hid the value.
    standing = {token: value for token, value in mapping.items() if value == token}
    leaked: set[str] = set()
    for text in _texts(payload):
        found = known_values_in(text, {**standing, **values}) if text else []
        if found:
            leaked.update(token for _, _, token in found)
            leaked.update(_tokens_that_mask(text, values, standing))
    numbers = known_numbers(values)
    leaked.update(numbers[digits][0] for digits in _numbers(payload) if digits in numbers)
    return sorted(leaked)


def _texts(value: Any, field: Any = None) -> Iterable[str]:
    """Every text of a JSON-like value the last check reads; see :func:`leaked_tokens`."""
    if isinstance(value, str):
        if field in _NAMING_FIELDS and _CODE_NAME.fullmatch(value):
            return
        parsed = json_container(value)
        if parsed is None:
            yield value
        else:
            yield from _texts(parsed)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and not _CODE_NAME.fullmatch(key):
                yield key
            yield from _texts(item, key)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _texts(item, field)


def _numbers(value: Any) -> Iterable[str]:
    """The digits of every whole number of a JSON-like value, in its JSON texts too."""
    if isinstance(value, str):
        parsed = json_container(value)
        if parsed is not None:
            yield from _numbers(parsed)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, int | float):
        digits = digits_of(value)
        if digits is not None:
            yield digits


def _tokens_that_mask(
    text: str, values: Mapping[str, str], standing: Mapping[str, str]
) -> list[str]:
    """The tokens whose whole values the masking rules would still find in `text`."""
    return [
        token
        for token, value in values.items()
        if known_values_in(text, {**standing, token: value}, parts=False)
    ]
