"""A phone number grouped as another country writes it, after words that say it is one.

"pod numerem telefonu 0274.59617057", "zadzwoń pod (700).7676529", "SMS na numer 0578 82910463":
a dot between the groups, a prefix in brackets and groups of other lengths are no shape a rule
reads as a phone on its own, since a date, a version, an amount and an invoice's number are written
with them too. Right after a word for a phone or for calling, the number is a phone whatever its
groups. After "pod numerem" and "na numer", which a case or an account follows as well, it is one
only where it opens as a phone does, with a zero, a plus or a bracket, and has its groups apart.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import cache

from polanon.guards._first_look import lowered, may_hold
from polanon.guards._labelled_numbers import Found

#: A piece of every label below.
WORDS: tuple[str, ...] = (
    *("telefon", "dzwo", "sms", "numer", "nr", "komórk", "komork", "fax", "faks", "kontakt"),
    *("call", "phone", "hotline", "reach", "text", "contact"),
)

_KIND = (
    r"(?:[ \t]+(?:kontaktow|kom[óo]rkow|stacjonarn|służbow|sluzbow|prywatn|alarmow|domow)\w{1,3})?"
)
_NUMBER = r"(?:[ \t]+(?:numer(?:em|u|ze)?|nr\b\.?))?"
#: Words that name a phone or calling: the number right after them is one.
_NAMED = (
    rf"(?:telefon(?:u|em|ie)?|telefoniczn\w{{1,3}}|kom[óo]rk\w{{1,3}}|faks\w{{0,2}}|fax)\b{_KIND}"
    rf"(?:[ \t]+(?:pod|na|od))?{_NUMBER}"
    rf"|(?:za|od)?dzwo[nń]\w{{0,6}}[ \t]+(?:pod|na)\b{_NUMBER}"
    rf"|sms(?:-?[a-z]{{1,2}})?[ \t]+(?:pod|na)\b{_NUMBER}"
    r"|(?:call(?:ing)?|reach(?:ed)?|text(?:ing)?)\b(?:[ \t]+[a-z]{2,10}){0,3}[ \t]+(?:at|on)\b"
    r"|(?:call|phone|hotline)\b"
)
#: Words a number of any kind follows.
_UNDER_A_NUMBER = r"(?:pod|na)[ \t]+(?:numer(?:em)?|nr\b\.?)|(?:kontakt|contact)(?=[ \t]*:)"
#: A bracket opens the number as well, unless it is the bracket of its prefix: "(069).7860789".
_SEP = r"[ \t]*(?:(?::|to\b|is\b|\((?!\+?\d{1,4}\)))[ \t]*)?"
#: A date is written with the same dots and hyphens: "rozmowa telefoniczna 12.05.2026".
_NO_DATE = r"(?!\d{1,2}([./-])\d{1,2}\1(?:\d{4}|\d{2})(?![ .-]?\d)|\d{4}-\d{2}-\d{2}(?![ .-]?\d))"
#: Groups of digits one sign apart, after a plus or a prefix in brackets if there is one. What
#: follows makes it something else: more groups, a time, a decimal part, a currency.
_VALUE = (
    rf"(?P<value>{_NO_DATE}(?:\(\+?\d{{1,4}}\)[ .-]?|\+)?\d{{1,12}}(?:[ .-]\d{{1,12}}){{0,6}})"
    r"(?![ .-]?\d|[:,/]\d|[ ]?(?:zł|zl|PLN|EUR|USD|%))"
)
#: A label opens a word, or follows a line break written out, as an export writes it: "\\nTel".
_FOUND = cache(
    lambda: re.compile(
        rf"(?:(?<![^\W\d_])|(?<=\\[nrt]))(?i:(?P<named>{_NAMED})|{_UNDER_A_NUMBER}){_SEP}{_VALUE}"
    )
)
#: How a phone opens, and that its groups stand apart.
_AS_A_PHONE = re.compile(r"[0+(].*[ .()-]")
#: Digits written together are a phone only with the prefix of a country before them: ten of
#: them after "zadzwoń pod numer" may be an entry of a register quoted there.
_TOGETHER = re.compile(r"\d+")
_ABROAD = re.compile(r"\+|00[1-9]")


def called_numbers(text: str, enabled: set[str]) -> Iterator[Found]:
    """Yield every phone number that follows words which say it is one."""
    if "PHONE" not in enabled or not may_hold(WORDS, text, lowered(text)):
        return
    for match in _FOUND().finditer(text):
        value = match["value"]
        if not 9 <= sum(sign.isdigit() for sign in value) <= 15:
            continue
        if match["named"] is None and _AS_A_PHONE.match(value) is None:
            continue
        if _TOGETHER.fullmatch(value.removeprefix("+")) and _ABROAD.match(value) is None:
            continue
        yield "PHONE", *match.span("value")
