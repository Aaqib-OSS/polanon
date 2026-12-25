"""Names and birth dates the rules left readable: A156 and A182 of the audit.

Each finding has cases that fail on the code before it, and texts of the same shape that must stay
readable. Invented data only. The numbers are those of ``docs/audyt/ZNALEZISKA.md``.
"""

import time

import pytest

from polanon import Anonymizer, default_guards

ANONYMIZER = Anonymizer(default_guards(with_ner=False))


def masked(text):
    result = ANONYMIZER.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# --- A156: a birth date before the words that name it ---


@pytest.mark.parametrize(
    ("text", "date"),
    [
        ("W dniu 12.03.1985 r. urodził się Jan Nowak", "12.03.1985"),
        ("12 marca 1985 roku w Radomiu urodziła się Anna Nowak.", "12 marca 1985"),
        ("Dnia 12 III 1985, w Zielonej Górze, urodził się Jan", "12 III 1985"),
        ("W dniu 12.03.1985 r. Jan Nowak urodził się w Radomiu.", "12.03.1985"),
        ("W dniu 12.03.1985 r.\nurodziła się Anna.", "12.03.1985"),
        ("W DNIU 12.03.1985 R. URODZIŁ SIĘ JAN NOWAK", "12.03.1985"),
        ("12.03.1985 r. przyszła na świat Anna", "12.03.1985"),
        ("12.03.1985 (data urodzenia)", "12.03.1985"),
        ("12.03.1985 to data urodzenia Jana", "12.03.1985"),
    ],
)
def test_a156_a_birth_date_before_the_words_that_name_it_is_masked(text, date):
    assert date not in masked(text)


@pytest.mark.parametrize(
    "text",
    [
        "W dniu 12.03.2024 r. podpisał umowę Jan Nowak",
        "Umowa z 12.03.2024 r. Urodziła się w Radomiu.",
        "Umowa z 12.03.2024 urodził się 5.04.1985",
        "W dniu 12.03.2024 r. urodziło się 15 dzieci",
        "12.03.2024 r. urodził się pomysł na firmę",
        "Wpis z 12.03.2024, data urodzenia: brak",
    ],
)
def test_a156_another_date_before_such_words_stays(text):
    assert "12.03.2024" in masked(text)


# --- A182: the second birth date, and a list of them ---


@pytest.mark.parametrize(
    "text",
    [
        "urodzeni {} i {}",
        "urodzeni odpowiednio {} i {}",
        "urodzonych {}, {} oraz 1.02.1990 r.",
        "urodzeni {} r. (Anna), {} r. (Jan)",
        "Anna i Jan, ur. {} i {}, zam. w Radomiu",
        "Daty urodzenia: {}, {}",
        "Daty urodzenia: Anna {}, Jan {}",
        "Data urodzenia:\n- {}\n- {}",
        "Data urodzenia:\n\n- {}\n- {}",
        "Data urodzenia:\r\n* Anna: {} r.,\r\n* Jan Nowak: {} r.",
        "Daty urodzenia:\n1. {}\n2. {}",
        "Dzieci urodzone:\n\u2013 {}\n\u2013 {}",
        "born {} and {}",
    ],
)
@pytest.mark.parametrize("dates", [("12.03.1985", "14.05.1987"), ("12 marca 1985", "1987-05-14")])
def test_a182_every_birth_date_of_a_list_is_masked(text, dates):
    found = masked(text.format(*dates))
    assert dates[0] not in found
    assert dates[1] not in found
    assert "1.02.1990" not in found


@pytest.mark.parametrize(
    "text",
    [
        "ur. 12.03.1985 i 14.05.2024 zatrudniony",
        "ur. 12.03.1985, 14.05.2024 podpisał umowę",
        "urodzeni 12.03.1985, 14.05.2024 podpisali umowę",
        "Data urodzenia:\n- 12.03.1985\n- Umowa: 14.05.2024",
        "Data urodzenia:\n- 12.03.1985\n\n- 14.05.2024",
        "Data umowy:\n- 12.03.2024\n- 14.05.2024",
        "Data urodzenia: brak\n\nSpotkania\n- 14.05.2024",
    ],
)
def test_a182_a_date_of_something_else_stays(text):
    assert "14.05.2024" in masked(text)


@pytest.mark.parametrize("piece", ["12.03.1985 i ", "ur. 12.03.1985, ", "urodzeni\n\n", "Anna; "])
def test_dates_and_cells_are_read_in_linear_time(piece):
    masked("warm up")
    started = time.perf_counter()
    ANONYMIZER.anonymize_sync("urodzeni " + piece * (20_000 // len(piece)))
    assert time.perf_counter() - started < 5
