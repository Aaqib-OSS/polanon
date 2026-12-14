"""The name of a town in its grammatical cases: whether two spellings name one town.

An address names a town in the nominative, "84-230 Rumia", the office of that town in the
genitive, "Urząd Miasta Rumi", and its court in the locative: "Sąd Rejonowy w Wejherowie" for
"84-200 Wejherowo". The search for known values finds a value as written, so with the towns of
courts and offices left readable, the town masked as where somebody lives went out in the name of
the office of that very town.

The words of a town's name are declined here as the nouns and adjectives that name Polish towns
decline: "Kraków", "Krakowa", "Krakowie"; "Rumia", "Rumi"; "Wejherowo", "Wejherowie"; "Kartuzy",
"Kartuzach"; "Łódź", "Łodzi"; "Nowy Sącz", "Nowym Sączu"; "Białystok", "Białymstoku". Two
spellings name one town when, word for word, they read as forms of one nominative: "Krakowie" and
"Krakowa" are both Kraków. The rules give more forms than Polish has, "Krakowu" among Kraków's,
since a form no town has costs nothing; but each form keeps the stem of its word, so a town of
another stem is never taken for it: "Słupcy" is not "Słupsk", nor "Lublińcu" "Lublin". Nor is a
town of more words: "Brzegu Dolnym" is not "Brzeg". Only a district may follow, after a hyphen:
"Krakowa-Śródmieścia" lies in Kraków.

Words are compared in lowercase and without Polish letters, as they are often typed.
"""

from __future__ import annotations

import re
from functools import lru_cache

from polanon.guards.names_pl import fold

#: How many words of towns stay read: a call compares the towns in the names of its courts and
#: offices with every place its mapping holds.
_READ_WORDS = 4096

_VOWELS = frozenset("aeiouy")

#: A consonant that softens before the "-e" of the locative, and what it becomes, written without
#: Polish letters: "Sopot", "Sopocie"; "Reda", "Redzie"; "Góra", "Górze"; "Koło", "Kole";
#: "Most", "Moście". A masculine or neuter noun takes "-u" after "k", "g" and "ch" instead:
#: "Gdańsku", "Elblągu", "Wałbrzychu".
_SOFTENED = (("st", "scie"), ("t", "cie"), ("d", "dzie"), ("r", "rze"), ("l", "le"))
#: A feminine noun softens these as well: "Ostrołęka", "Ostrołęce"; "Praga", "Pradze".
_SOFTENED_FEMININE = (("ch", "sze"), ("k", "ce"), ("g", "dze"), *_SOFTENED)

#: The endings of a feminine noun in "-a", after its stem: "Warszawy", "Ostrołęki", "Marii",
#: "Warszawie", "Warszawę", "Warszawą", "Warszawo". "Gdynia" and "Rumia" also take none: "Gdyni".
_FEMININE = ("y", "i", "ie", "e", "a", "o")
#: Of a feminine noun ending in a consonant: "Łodzi", "Bydgoszczy", "Łodzią", "Bydgoszczą".
_FEMININE_CONSONANT = ("i", "y", "ia", "a")
#: Of a masculine noun: "Gdańska", "Sopotu", "Gdańskowi", "Krakowem", "Gdańskiem", "Krakowie".
_MASCULINE = ("a", "u", "owi", "em", "iem", "ie")
#: Of a masculine noun whose last consonant is soft: "Wrocławia", "Torunia", "Radomiu",
#: "Zamościem".
_SOFT_MASCULINE = ("ia", "iu", "iowi", "iem")
#: The last consonants that may be soft: a labial, as in "Wrocław", and "n", "s", "c" and "z",
#: which stand for "ń", "ś", "ć" and "ź" without Polish letters, as in "Toruń".
_SOFTENED_BY_I = frozenset("wmbpfnscz")
#: Last consonants of a masculine noun that no feminine one ends with: "Gdańsk" is no "Łódź".
_HARD = frozenset("kghtdr")
#: Of a neuter noun: "Wejherowa", "Wejherowu", "Wejherowem", "Kłodzkiem", "Wejherowie", "Opolu".
_NEUTER = ("a", "u", "em", "iem", "ie")
#: Of a plural noun: "Kartuz", "Kartuzom", "Kartuzami", "Kartuzach".
_PLURAL = ("", "om", "ami", "ach")
#: Of an adjective: "Nowy", "Nowego", "Nowym"; "Wielkopolski", "Wielkopolskim"; "Zielona",
#: "Zielonej"; "Mazowieckie", "Mazowieckich"; and the "Zakopanem" the town keeps from old Polish.
_ADJECTIVE = (
    *("y", "ego", "emu", "ym", "a", "ej", "e", "ych", "ymi", "em"),
    *("i", "iego", "iemu", "im", "ia", "iej", "ie", "ich", "imi"),
)

#: Words of towns that decline unlike their endings: the "Mieście" of "Nowe Miasto", the "Wsi" of
#: "Wieś", and the two towns whose adjective is written together with their noun.
_IRREGULAR: dict[str, tuple[str, ...]] = {
    "miasto": ("miescie",),
    "wies": ("wsi", "wsia"),
    "bialystok": ("bialegostoku", "bialemustokowi", "bialymstokiem", "bialymstoku"),
    "krasnystaw": ("krasnegostawu", "krasnemustawowi", "krasnymstawem", "krasnymstawie"),
}
_IRREGULAR_NOMINATIVES = {form: word for word, forms in _IRREGULAR.items() for form in forms}

#: Every ending the forms are written with after a stem, softened ones included, and none.
_ENDINGS = tuple(
    sorted(
        {
            *_FEMININE,
            *_FEMININE_CONSONANT,
            *_MASCULINE,
            *_SOFT_MASCULINE,
            *_NEUTER,
            *_PLURAL,
            *_ADJECTIVE,
            *(soft for _, soft in _SOFTENED_FEMININE),
        },
        key=len,
        reverse=True,
    )
)
#: What an ending may have taken off its stem: the "t" that "-cie" softened in "Sopocie", the "i"
#: of "Rumia" that "Rumi" ends with.
_TAKEN_OFF = ("", "t", "d", "r", "l", "st", "ch", "k", "g", "i")
#: The endings of a nominative.
_NOMINATIVES = ("", "a", "o", "e", "y", "i", "ie")

#: How many letters at the end of a word its cases may change: "Bolesławiec", "Bolesławca".
_LONGEST_CHANGE = 4

#: Regions abbreviated after a town, and the stems of the adjectives they stand for: "Gorzów
#: Wlkp." is "Gorzowie Wielkopolskim".
_ABBREVIATED: dict[str, tuple[str, ...]] = {
    "wlkp": ("wielkopolsk",),
    "maz": ("mazowieck",),
    "sl": ("slask",),
    "lub": ("lubelsk", "lubusk"),
    "pom": ("pomorsk",),
    "kuj": ("kujawsk",),
}

#: The capital's "m.st." in front of its name, "m. st. Warszawy": no word of the town.
_CAPITAL_CITY = re.compile(r"^(?i:m\.[ \t]?st\.)[ \t]*")
_WORD = re.compile(r"[^\W\d_]+")


def same_town(written: str, known: str) -> bool:
    """Return whether `written` names the town `known` names, in the same case or another.

    The two are read word by word, each word as a form of one nominative, as the module says.
    `written` may go on past the words of `known` only after a hyphen, as a district does:
    "Krakowa-Śródmieścia" is Kraków's, "Brzegu Dolnym" is no "Brzeg". A value with a digit in it
    names no town.

    Args:
        written: the town as a name of a court or an office writes it, as the guards read it.
        known: a place masked in the text or the conversation, as the guards read it.
    """
    town, place = _parts(written), _parts(known)
    if not town or not place or len(town) < len(place):
        return False
    if len(town) > len(place) and town[len(place) - 1][1] != "-":
        return False
    return all(_same_word(word, other) for (word, _), (other, _) in zip(town, place, strict=False))


def forget() -> None:
    """Drop the words of towns read for the latest calls: where people live, among them."""
    _readings.cache_clear()


def _parts(value: str) -> tuple[tuple[str, str], ...]:
    """Return the words of a town's name, folded, each with what follows it: "-", " " or ""."""
    value = _CAPITAL_CITY.sub("", value.strip())
    if any(char.isdigit() for char in value):
        return ()
    words = list(_WORD.finditer(value))
    parts = []
    for index, word in enumerate(words):
        separator = ""
        if index + 1 < len(words):
            separator = "-" if "-" in value[word.end() : words[index + 1].start()] else " "
        parts.append((fold(word[0]), separator))
    return tuple(parts)


def _same_word(word: str, other: str) -> bool:
    """Return whether two folded words are one word of a town's name, in one case or two."""
    word = _IRREGULAR_NOMINATIVES.get(word, word)
    other = _IRREGULAR_NOMINATIVES.get(other, other)
    if word == other or _abbreviates(word, other) or _abbreviates(other, word):
        return True
    if word[:1] != other[:1]:
        return False
    if _shared(word, other) < min(len(word), len(other)) - _LONGEST_CHANGE:
        return False
    return not _readings(word).isdisjoint(_readings(other))


def _shared(word: str, other: str) -> int:
    """Return how many letters two words begin with in common."""
    for index, (letter, another) in enumerate(zip(word, other, strict=False)):
        if letter != another:
            return index
    return min(len(word), len(other))


def _abbreviates(short: str, word: str) -> bool:
    """Return whether `short` is a region abbreviated after a town that `word` writes in full."""
    return any(word.startswith(stem) for stem in _ABBREVIATED.get(short, ()))


@lru_cache(maxsize=_READ_WORDS)
def _readings(word: str) -> frozenset[str]:
    """Return the nominatives a folded word of a town's name may be a form of, itself among them.

    A nominative is guessed by taking an ending off, giving back what the ending took off its
    stem and putting a nominative's ending on, and kept only when its forms give the word back.
    """
    found = {word}
    if word in _IRREGULAR_NOMINATIVES:
        found.add(_IRREGULAR_NOMINATIVES[word])
    for ending in _ENDINGS:
        if not word.endswith(ending) or len(word) - len(ending) < 2:
            continue
        base = word[: len(word) - len(ending)]
        for stem in _stems_before(base):
            for nominative in _NOMINATIVES:
                guess = stem + nominative
                if guess not in found and word in _forms(guess):
                    found.add(guess)
    return frozenset(found)


def _stems_before(base: str) -> set[str]:
    """Return the stems a word without its ending may come from, the "-ie-" of "-iec" among them."""
    stems = {base + taken for taken in _TAKEN_OFF}
    if base.endswith("c"):
        stems.update((base[:-1] + "iec", base[:-1] + "ec"))  # "Bolesławca", "Mielca"
    if base.endswith("k"):
        stems.add(base[:-1] + "ek")  # "Głogówka"
    return stems


def _forms(word: str) -> frozenset[str]:
    """Return the forms of a folded word of a town's name in every case, read as a nominative."""
    forms = {word, *_IRREGULAR.get(word, ())}
    last = word[-1:]
    if last == "a":  # "Warszawa", "Rumia", "Zielona"
        stem = word[:-1]
        forms.update(stem + ending for ending in _FEMININE)
        if stem.endswith("i"):
            forms.add(stem)
        forms.update(_softened(stem, _SOFTENED_FEMININE))
        forms.update(_adjective(word))
    elif last == "o":  # "Wejherowo", "Kłodzko", "Koło"
        stem = word[:-1]
        forms.update(stem + ending for ending in _NEUTER)
        forms.update(_softened(stem, _SOFTENED))
    elif last == "e":  # "Opole", "Kielce", "Zakopane", "Mazowieckie"
        stem = word[:-1]
        forms.update(stem + ending for ending in (*_NEUTER, *_PLURAL))
        forms.update(_adjective(word))
    elif last in ("y", "i"):  # "Kartuzy", "Suwałki", "Nowy", "Wielkopolski"
        forms.update(word[:-1] + ending for ending in _PLURAL)
        forms.update(_adjective(word))
    elif last and last not in _VOWELS:  # "Kraków", "Toruń", "Bolesławiec", "Łódź"
        for stem in _masculine_stems(word):
            forms.update(stem + ending for ending in _MASCULINE)
            forms.update(_softened(stem, _SOFTENED))
            if stem[-1] in _SOFTENED_BY_I:
                forms.update(stem + ending for ending in _SOFT_MASCULINE)
        if last not in _HARD:
            forms.update(word + ending for ending in _FEMININE_CONSONANT)
    return frozenset(forms)


def _softened(stem: str, table: tuple[tuple[str, str], ...]) -> set[str]:
    """Return the locative of `stem` with its last consonant softened, if the table softens it."""
    for hard, soft in table:
        if stem.endswith(hard):
            return {stem[: len(stem) - len(hard)] + soft}
    return set()


def _adjective(word: str) -> set[str]:
    """Return the forms of a folded adjective: "Nowy", "Zielona", "Zakopane", "Mazowieckie"."""
    stem = word[:-2] if word.endswith("ie") else word[:-1]
    return {stem + ending for ending in _ADJECTIVE}


def _masculine_stems(word: str) -> set[str]:
    """Return the stems a masculine noun declines on: "Bolesławiec", "Bolesławc"; "Mielc"."""
    stems = {word}
    if word.endswith("iec"):
        stems.add(word[:-3] + "c")
    elif word.endswith("ec"):
        stems.add(word[:-2] + "c")
    elif word.endswith("ek"):
        stems.add(word[:-2] + "k")
    return stems
