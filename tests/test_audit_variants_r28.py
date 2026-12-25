"""What the fourth check of the audit found beside the fixes it looked at: A203-A212.

Each finding has cases that fail on the code before it, and texts of the same shape that must stay
readable. Invented data only. The numbers are those of ``docs/audyt/ZNALEZISKA.md``.
"""

import time

import pytest

from polanon import Anonymizer, default_guards
from polanon._view import detection_view

ANONYMIZER = Anonymizer(default_guards(with_ner=False))


def masked(text):
    result = ANONYMIZER.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# --- A203: the marks of Markdown between a label and its value ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Hasło:** Zima2026!", "**Hasło:** <SEKRET_1>"),
        ("**Hasło**: Zima2026!", "**Hasło**: <SEKRET_1>"),
        ("*Hasło:* Zima2026!", "*Hasło:* <SEKRET_1>"),
        ("__Hasło:__ Zima2026!", "__Hasło:__ <SEKRET_1>"),
        ("- **Hasło tymczasowe:** Zima2026!", "- **Hasło tymczasowe:** <SEKRET_1>"),
        ("**PIN:** `4321`", "**PIN:** `<SEKRET_1>`"),
        ("**PESEL:** 210112016", "**PESEL:** <PESEL_1>"),
        ("**Data urodzenia:** 12.03.1985", "**Data urodzenia:** <DATA_URODZENIA_1>"),
        ("Data urodzenia: `12.03.1985`", "Data urodzenia: `<DATA_URODZENIA_1>`"),
        ("**Nazwisko:** Żółw", "**Nazwisko:** <OSOBA_1>"),
        ("__Nazwisko:__ Żółw", "__Nazwisko:__ <OSOBA_1>"),
        ("Nazwisko: **Żółw**", "Nazwisko: **<OSOBA_1>**"),
        ("**Miasto:** Radom", "**Miasto:** <MIEJSCE_1>"),
        ("**KRS:** 123456", "**KRS:** <KRS_1>"),
        ("**Hasło:**\u00a0Zima2026!", "**Hasło:**\u00a0<SEKRET_1>"),
    ],
)
def test_a203_a_label_in_bold_names_its_value(text, expected):
    assert masked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "**Hasło: Zima2026!** Potem Zima2026! dalej",
        "Hasło to **Zima2026!**, potem Zima2026! dalej",
        "Hasło to `Zima2026!`, potem Zima2026! dalej",
    ],
)
def test_a203_the_marks_are_no_part_of_the_value(text):
    """Taken with them, the password was not known again where it stood without."""
    assert "Zima2026" not in masked(text)


@pytest.mark.parametrize(
    "text",
    [
        "**Uwaga:** 12 osób",
        "**Termin:** 12.03.2024",
        "**Dział:** Kadry",
        "**Hasło** należy zmienić",
        "def f(*args, **kwargs): return 2**3",
        "2 ** 3: 4 ** 5",
        "`x`: `y`",
        "**Hasło:** `minimum 8 znaków`",
    ],
)
def test_a203_marks_around_anything_else_change_nothing(text):
    assert masked(text) == text


def test_a203_every_character_keeps_its_place():
    text = "**Hasło:** `Zima2026!`"
    view = detection_view(text)
    assert view is not None
    assert len(view.text) == len(text)
    assert view.starts == list(range(len(text)))
    assert view.ends == list(range(1, len(text) + 1))


@pytest.mark.parametrize("piece", ["**a", "**a:**", "*", "_", "`", ": `a", "**a b: ", "to *"])
def test_a203_marks_are_read_in_linear_time(piece):
    started = time.perf_counter()
    detection_view((piece * 100_000)[:100_000])
    assert time.perf_counter() - started < 2


# --- A204: Marek, a brand in lowercase, with a surname nothing else tells ---


@pytest.mark.parametrize(
    "text", ["Klient: Marek Żółw", "Marek Kozioł podpisał umowę.", "Dzwonił Mikołaj Żółw."]
)
def test_a204_marek_with_a_capital_takes_the_name_after_him(text):
    assert not any(name in masked(text) for name in ("Marek", "Mikołaj", "Żółw", "Kozioł"))


@pytest.mark.parametrize(
    "text", ["nowych marek Kozioł", "MAREK ODZIEŻOWYCH", "Lista marek: Toyota", "Marek nie ma"]
)
def test_a204_brands_stay(text):
    assert masked(text) == text
