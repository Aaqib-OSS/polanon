"""German, British and American addresses, read outwards from their postcode.

A street without a street's word in it, "Am Alten Markt 5" or "12 The Green", is a capitalised
phrase and a number, the shape of "Windows 11" and "Chapter 7". A town is one capitalised word. The
postcode is what tells them: in Germany it stands between the street and the town, in Britain and
America after both. So each reader here starts from a postcode in its official shape and looks at
the words beside it, a line above too, where an address block has them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

#: One finding: entity type, start and end.
Found = tuple[str, int, int]


def _words(block: str) -> frozenset[str]:
    """Split a whitespace-separated block, which keeps long word lists readable."""
    return frozenset(block.split())


_UPPER = "A-ZÀ-ÖØ-ÞĀĂĄĆČĎĐĘĚŁŃŇŐŒŘŚŠŤŮŰŹŻŽ"
_CAP = rf"[{_UPPER}][\w'\u2019-]{{0,40}}"
#: How far from a postcode its street may start.
_REACH = 140

# ---------- Germany, and towns after a postcode anywhere ----------

#: Small words inside a town's name: "Frankfurt am Main", "Rothenburg ob der Tauber".
_TOWN_LINK = r"(?:am|an[ ]der|im|in[ ]der|bei|ob[ ]der|vor[ ]der|sur|sous|aan[ ]den|d['\u2019])"
#: The names towns share, told apart by a second word: "Bad Homburg", "Den Haag", "La Rochelle".
_TOWN_OPENS = (
    r"(?:Bad|Sankt|St\.|Den|Las?|Le|Les|Los|New|Neu|San|Santa|Stara|Nov[aáéý]|Gro(?:ß|ss)|Klein)"
)
_TOWN_AFTER = (
    rf"(?:{_TOWN_OPENS}[ ])?{_CAP}(?:[ ]{_TOWN_LINK}[ ]?{_CAP}|[ ]?\((?:{_CAP})\)|/{_CAP})?"
)
_TOWN_NEXT = re.compile(rf"[ \t]+(?P<town>{_TOWN_AFTER})")
#: Capitalised words after five digits that count them: German writes every noun with a capital.
_COUNTED = _words(
    """
    euro eur usd chf gbp pln sek dkk nok mark franken dollar cent stück stk personen menschen
    besucher teilnehmer einwohner mitarbeiter kunden exemplare tonnen liter meter kilometer km kg
    wörter zeichen seiten zeilen punkte stunden tage jahre mal schritte artikel datensätze nutzer
    users rows words items units people sztuk osób
    """
)

_HOUSE = r"\d{1,4}(?:[ ]?[a-z](?![\w]))?(?:[ ]?[-\u2013/+][ ]?\d{1,4}(?:[ ]?[a-z](?!\w))?)?"
#: What tells a German street: the preposition it starts with, or the word it ends in.
_GERMAN_STREET = re.compile(
    r"(?<![\w-])(?P<street>(?:"
    r"(?:Am|Im|Zum|Zur|Beim|Vorm|(?:An|Auf|In|Unter|Hinter|Vor|Bei|Neben|Zwischen)[ ]de[rnm])"
    rf"(?:[ ]{_CAP}){{1,3}}"
    rf"|(?:{_CAP}[ ]){{0,2}}(?:[{_UPPER}][\w-]{{0,40}}(?:stra(?:ß|ss)e|str\.|gasse|weg|platz|allee"
    r"|damm|ring|ufer|markt|hof|berg|graben|chaussee|steig|wall|zeile|stieg|garten|br(?:ü|ue)cke)"
    r"|Stra(?:ß|ss)e|Str\.|Gasse|Weg|Platz|Allee|Damm|Ring|Ufer|Markt|Hof|Chaussee|Steig|Pfad)"
    rf")[ ]{_HOUSE})[ \t]*(?:,[ \t]*|\r?\n[ \t]*)"
    rf"(?P<code>(?:DE?-)?\d{{5}})[ ]+(?P<town>{_TOWN_AFTER})"
)
#: "Im Jahr 2025, 10117 Besucher" is a year.
_NOT_A_STREET = re.compile(
    r"(?:Am|Im|Zum|Zur)[ ](?:Jahre?|Kapitel|Januar|Februar|März|April|Mai|Juni|Juli|August"
    r"|September|Oktober|November|Dezember)\b"
)


def _is_a_town(name: str) -> bool:
    return len(name) > 1 and name.split()[0].lower() not in _COUNTED


def town_after(text: str, end: int) -> tuple[int, int] | None:
    """Return where the town right after a postcode stands, or None when no town does."""
    match = _TOWN_NEXT.match(text, end)
    if match is None or not _is_a_town(match["town"]):
        return None
    return match.span("town")


def _german(text: str) -> Iterator[Found]:
    """Yield "Am Alten Markt 5", "28195" and "Bremen"."""
    for match in _GERMAN_STREET.finditer(text):
        if _NOT_A_STREET.match(match["street"]) or not _is_a_town(match["town"]):
            continue
        yield "ADDRESS", *match.span("street")
        yield "POSTAL_CODE", *match.span("code")
        yield "LOCATION", *match.span("town")


# ---------- Britain and America ----------

_STATES = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia"
    "|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts"
    "|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey"
    "|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania"
    "|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington"
    "|West Virginia|Wisconsin|Wyoming"
)
_STATE_CODES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV"
    "|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY"
)
#: A postcode that ends an address. Named "code" where no other rule finds it.
_ENDS_AN_ADDRESS = re.compile(
    r"\b(?:[A-Z]{1,2}\d[A-Z\d]?[ ]\d[ABD-HJLNP-UW-Z]{2}"
    rf"|(?P<state>{_STATE_CODES})[ ]{{1,2}}\d{{5}}(?:-\d{{4}})?"
    rf"|(?P<code>(?:{_STATES})[ ]\d{{5}}(?:-\d{{4}})?))(?![\w-])"
)
#: The town that ends the text before a postcode: "Milton Keynes", "Stoke-on-Trent", "Santa Fe".
_TOWN_BEFORE = re.compile(
    rf"(?<![\w'\u2019&-])"
    rf"(?P<town>{_CAP}(?:[ ](?:(?:upon|on|under|by|in|le|the|of)[ ])?{_CAP}){{0,2}})"
    r"(?P<gap>[ ]*,?[ ]*(?:\r?\n[ ]*)?)\Z"
)
_STREET_WORD = re.compile(
    r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd|Way|Place|Pl|Court|Ct"
    r"|Square|Sq|Terrace|Ter|Close|Crescent|Parkway|Pkwy|Highway|Hwy|Row|Mews|Gardens|Grove"
    r"|Circle|Cir|Trail|Loop|Plaza|Broadway|Quay|Parade)\.?"
)
_UNIT = (
    r"(?:(?:Flat|Unit|Apartment|Apt|Suite|Ste|Studio|Floor|Room|Rm)\.?[ ]#?\d{0,4}[A-Za-z]?"
    r"|#[ ]?\d{1,4}[A-Za-z]?)"
)
#: The street before the town, with the flat or the suite on either side of it: "Flat 4B, 12
#: Kingfisher Road", "1234 N Maple St Apt 5B".
_STREET_BEFORE = re.compile(
    rf"(?<![\w.,/-])(?P<street>(?:{_UNIT},?[ ])?\d{{1,5}}[A-Za-z]?(?:[-\u2013]\d{{1,5}}[A-Za-z]?)?"
    rf"(?:[ ](?:{_CAP}|\d{{1,3}}(?:st|nd|rd|th)|of|the)\.?){{0,4}}[ ]{_CAP}\.?(?:,?[ ]{_UNIT})?)"
    r"[ ]*,?[ ]*(?:\r?\n[ ]*)?\Z"
)
#: Words before a postcode that are no town: "Order OK 54321", "BILLING AB4 1TX".
_NOT_TOWNS = _words(
    """
    order ticket status ref reference code number id invoice version part item model case room
    chapter table figure page section level step windows postcode zip billing delivery shipping
    address home office from the regulation
    """
)


def _british_and_american(text: str) -> Iterator[Found]:
    """Yield the town before a postcode and the street before the town."""
    for code in _ENDS_AN_ADDRESS.finditer(text):
        window = text[max(0, code.start() - _REACH) : code.start()]
        offset = code.start() - len(window)
        town = _TOWN_BEFORE.search(window)
        if town is None:
            continue
        start, end = town.span("town")
        # "12 Kingfisher Road Bristol": the town starts after the last word of the street.
        words = list(re.finditer(r"\S+", window[start:end]))
        of_the_street = [w for w in words[:-1] if _STREET_WORD.fullmatch(w[0])]
        if of_the_street:
            start += words[words.index(of_the_street[-1]) + 1].start()
        name = window[start:end]
        if name.split()[0].lower() in _NOT_TOWNS or _STREET_WORD.fullmatch(words[-1][0]):
            continue
        street = _STREET_BEFORE.search(window[:start])
        if (code["state"] or code["code"]) and street is None and "," not in town["gap"]:
            continue  # "Samochód WA 12345" is a car from Warsaw, not a town in Washington
        yield "LOCATION", offset + start, offset + end
        if code["code"]:
            yield "POSTAL_CODE", *code.span("code")
        if street is not None:
            yield "ADDRESS", offset + street.start("street"), offset + street.end("street")


#: What a text must hold for either reader to find an address. Most texts do not.
_ANY_CODE = re.compile(r"(?<!\d)\d{5}(?!\d)|\b[A-Z]{1,2}\d[A-Z\d]?[ ]\d[A-Z]{2}\b")


def foreign_addresses(text: str) -> Iterator[Found]:
    """Yield the streets, postcodes and towns of German, British and American addresses."""
    if _ANY_CODE.search(text) is None:
        return
    yield from _german(text)
    yield from _british_and_american(text)
