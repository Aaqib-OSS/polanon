"""Names and birth dates the rules left readable: A155, A156, A182 and A184 of the audit.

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


# --- A155: a surname in the cell beside a first name, in a table without headings ---


@pytest.mark.parametrize(
    "text",
    [
        "| Szczepan | Żółw |",
        "|Szczepan|Żółw|",
        "Szczepan;Żółw;600",
        '"Szczepan";"Żółw";"600"',
        "Szczepan,Żółw,600",
        "1;Szczepan;Żółw;Radom",
        "SZCZEPAN;ŻÓŁW;600",
        "| Marek | Żółw |",
        "| Anna Maria | Żółw |",
        "| Żółw | Szczepan | Radom |",
        "Żółw\tSzczepan\t600",
        "| Szczepan | Żółw | tel. | 5 |",
        "| | |\n|---|---|\n| Szczepan | Żółw |",
        "| Szczepan | Żółw |\n|---|---|\n| Anna | Kowalska |",
        "| Anna | Kowalska |\n| Szczepan | Żółw |\n| Piotr | Radom |",
        "| Róża | Żółw |\n| Anna | Kowalska |",
    ],
)
def test_a155_a_surname_beside_a_first_name_is_masked_without_a_heading(text):
    found = masked(text)
    assert "żółw" not in found.lower()
    assert "Radom" in found or "Radom" not in text


@pytest.mark.parametrize("surname", ["Marzec", "Maj", "Sobota"])
def test_a155_a_month_is_a_surname_in_a_column_of_them(surname):
    assert surname not in masked(f"| Anna | Kowalska |\n| Szczepan | {surname} |")
    assert surname in masked(f"| Szczepan | {surname} |")


def test_a155_the_first_name_and_the_surname_stay_in_cells_of_their_own():
    assert masked("| Szczepan | Żółw |") == "| <OSOBA_1> | <OSOBA_2> |"


@pytest.mark.parametrize(
    "beside",
    [
        *("Radom", "Kraków", "Gliwice", "Wejherowo", "Karpacz", "Polska", "Bielsko-Biała"),
        *("Marketing", "Księgowość", "Kadry", "Sprzedaż", "Administracja", "Logistyka", "HR"),
        *("Spawalnia", "Ekspedycja", "Zwolniony"),
        *("Kierownik", "Magazynier", "Specjalista", "Tester"),
        *("Aktywny", "Nowy", "Tak", "Urlop", "Styczeń", "tak", "2024", "-"),
    ],
)
@pytest.mark.parametrize("row", ["| Szczepan | {} |", "Szczepan;{};600", "Szczepan,{},600"])
def test_a155_a_town_a_department_or_a_remark_beside_a_first_name_stays(row, beside):
    assert beside in masked(row.format(beside))


@pytest.mark.parametrize(
    ("text", "stays"),
    [
        ("| Szczepan | Radom |\n| Anna | Karpacz |", "Karpacz"),  # the column holds towns
        ("| Imię | Dział |\n|---|---|\n| Szczepan | Zjazd |", "Zjazd"),  # its heading says what
        ("imie;rola;kwota\nSzczepan;Goniec;100", "Goniec"),
        ("Szczepan, Dziękuję za pismo", "Dziękuję"),
        ("Drogi Szczepan,\nDziękuję", "Dziękuję"),
        ("Przyszli: Szczepan; Potem cisza.", "Potem"),
        ("| Marka | Toyota |", "Toyota"),
        ("| Róża | Czerwona |", "Czerwona"),  # a flower and its colour, as likely
    ],
)
def test_a155_what_is_no_surname_in_its_place_stays(text, stays):
    assert stays in masked(text)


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


# --- A184: an adjectival surname, "MARKA" and a family ---


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("Anna Biała", "Potem {} nie zastano."),
        ("Anna Konieczna", "Pismo dla {} wysłano."),
        ("Anna Długa", "Pismo dla {} wysłano."),
        ("Anna Nowakowa", "Pismo dla {} wysłano."),
    ],
)
def test_a184_a_woman_s_adjectival_surname_is_masked_in_its_cases(name, text):
    stem = name.split()[1][:-1]
    form = stem + ("iej" if stem.endswith("g") else "ej")
    assert form not in masked(f"Podpisała {name}. " + text.format(form))
    assert stem + "ą" not in masked(f"Podpisała {name}. Umowa z {stem}ą wygasła.")


@pytest.mark.parametrize(
    ("first", "later"),
    [("Anny Białej", "Biała"), ("Annie Długiej", "Długa"), ("Adama Białego", "Biały")],
)
def test_a184_the_nominative_after_another_case_is_masked(first, later):
    assert later not in masked(f"Pismo do {first}. Umowę podpisuje {later} osobiście.")


@pytest.mark.parametrize(
    "text",
    [
        "ANEKS DLA MARKA KOZŁA",
        "UMOWA DLA MARKA KOZŁA Z RADOMIA",
        "WNIOSEK MARKA KOZŁA",
        "Aneks dla Marka Kozła.",
    ],
)
def test_a184_marek_in_the_genitive_is_masked_with_his_surname(text):
    found = masked(text).lower()
    assert "marka" not in found
    assert "kozła" not in found


@pytest.mark.parametrize(
    "text",
    [
        "NOWA MARKA ODZIEŻY",
        "MARKA KOZŁA",
        "UMOWA: MARKA PREMIUM",
        "Umowa dotyczy: marka własna",
        "Nowa marka odzieży",
        "z marka Toyota",
    ],
)
def test_a184_a_brand_stays(text):
    assert masked(text) == text


@pytest.mark.parametrize(
    ("name", "text", "form"),
    [
        ("Szczepan Wąż", "Spotkanie u Wężów w piątek.", "Wężów"),
        ("Szczepan Wąż", "Wężowie nie przyszli.", "Wężowie"),
        ("Szczepan Wąż", "Umowa z Wężami i Państwa Wężów.", "Węż"),
        ("Adam Sokół", "Byłem u Sokołów wczoraj.", "Sokołów"),
        ("Anna Duda", "Byłem u Dudów wczoraj.", "Dudów"),
        ("Anna Kowalska", "Byłem u Kowalskich wczoraj.", "Kowalskich"),
        ("Jan Kowalski", "Wczoraj Kowalscy milczeli.", "Kowalscy"),
        ("Anna Biała", "Byłem u Białych wczoraj.", "Białych"),
        ("Annie Kowalskiej", "Byłem u Kowalskich wczoraj.", "Kowalskich"),
    ],
)
def test_a184_a_family_is_masked_after_one_of_its_people(name, text, form):
    assert form not in masked(f"Klient: {name}. {text}")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("Adam Sokół", "Jedziemy przez Sokołów i Sokołów Podlaski."),
        ("Adam Kur", "Mieszka w Kurowie."),
        ("Adam Kozieł", "Byliśmy w Kozłach."),
        ("Adam Wąż", "Wężów nie widać, boi się wężów."),
        ("Anna Biała", "Mieszka w Białej Podlaskiej, w białej koszuli."),
        ("Anna Kowalska", "Kowalskich nie ma w kowalskim fachu."),
    ],
)
def test_a184_a_town_and_an_animal_stay(name, text):
    assert masked(f"Klient: {name}. {text}").endswith(text)
