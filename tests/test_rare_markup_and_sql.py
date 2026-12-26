"""Values in markup and SQL written in a rarer way: A197 of the audit, case by case.

Each case has texts that fail on the code before it, and texts of the same shape that must stay
readable. Invented data only. The numbers are those of ``docs/audyt/ZNALEZISKA.md``.
"""

import pytest

from polanon import Anonymizer, default_guards

ANONYMIZER = Anonymizer(default_guards(with_ner=False))


def masked(text):
    result = ANONYMIZER.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# --- A197 (a): an element that never closes ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<nazwisko>Żółw", "<nazwisko><OSOBA_1>"),
        ("<nazwisko>Żółw\nWniosek przyjęto.", "<nazwisko><OSOBA_1>\nWniosek przyjęto."),
        ("wpis: <nazwisko>Żółw  \r\n", "wpis: <nazwisko><OSOBA_1>  \r\n"),
        ("<dzial>Kadry\n<nazwisko>Żółw\n", "<dzial>Kadry\n<nazwisko><OSOBA_1>\n"),
        ("<krs>123456\n<miasto>Karlino", "<krs><KRS_1>\n<miasto><MIEJSCE_1>"),
        ("&lt;nazwisko&gt;Żółw", "&lt;nazwisko&gt;<OSOBA_1>"),
        ('<pole nazwa="nazwisko">Żółw', '<pole nazwa="nazwisko"><OSOBA_1>'),
        ("<haslo>zielonykot", "<haslo><SEKRET_1>"),
    ],
)
def test_a197a_an_element_that_never_closes_names_its_line(text, expected):
    assert masked(text) == expected


def test_a197a_every_line_of_a_long_log_is_read():
    text = "<nazwisko>Żółw\n" + "<nazwisko>Bździągwa\n" * 100
    hidden = masked(text)
    assert "Żółw" not in hidden
    assert "Bździągwa" not in hidden


@pytest.mark.parametrize(
    "text",
    [
        "<div>Żółw",
        "<nazwisko>\nWniosek przyjęto.",
        "Szanowny Panie <nazwisko> Dziękujemy",
        "List<Nazwisko>Lista",
        "scp plik <user>:<password>@localhost",
        "mysql -p <password> baza",
        "<haslo>Wpisz nowe hasło",
        "<nazwisko>Pole wymagane",
        "<nazwisko>Nazwisko",
        '<a name="miasto">Aktualności',
    ],
)
def test_a197a_a_tag_that_names_no_value_stays(text):
    assert masked(text) == text
