"""R71: numbers after a label in more of the ways people write them, and rows of uneven length.

Every rule stands beside the text it must leave alone. All the data is invented.
"""

import time

import pytest

from polanon import Anonymizer, MaskedTurn, default_guards
from polanon.guards.recognizers_pl import RegexGuard

RULES_ONLY = Anonymizer(default_guards(with_ner=False))
CUSTOMER, CONTRACT = "<NR_KLIENTA_1>", "<NR_UMOWY_1>"


def masked(text: str) -> str:
    result = RULES_ONLY.anonymize_sync(text)
    assert RULES_ONLY.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# ---------- A255: numbers after a label ----------


@pytest.mark.parametrize(
    "label",
    [
        "Moja umowa ma numer ",
        "Polisa nosi nr ",
        "Umowie nadano numer ",
        "Umowa została zarejestrowana pod numerem ",
        "umowa o świadczenie usług telekomunikacyjnych nr ",
        "umowa o świadczenie usług drogą elektroniczną nr ",
        "Umowa kompleksowa dostarczania paliwa gazowego nr ",
        "umowa o roboty budowlane nr ",
        "polisa mieszkaniowa seria AB numer ",
        "nr ubezpieczenia ",
        "The policy has number ",
    ],
)
def test_a255_a_contract_is_masked_in_the_words_of_a_sentence(label):
    assert masked(f"{label}4471229018, pilne") == f"{label}{CONTRACT}, pilne"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Klient (nr ", ") prosi"),
        ("Pacjentka (ID: ", ") prosi"),
        ("Abonent [numer ", "] prosi"),
        ("Klient ma numer ", " od maja"),
        ("Jestem klientem, numer ", " od maja"),
        ("kod klienta: ", " od maja"),
        ("Kod klienta ", " od maja"),
        ("symbol klienta: ", " od maja"),
        ("Customer (no. ", ") called"),
        ("customer code: ", " is new"),
        ("our customer ref. ", " is new"),
    ],
)
def test_a255_a_customer_is_masked_in_brackets_and_by_a_code(before, after):
    assert masked(f"{before}88120034{after}") == f"{before}{CUSTOMER}{after}"


def test_a255_the_number_of_a_named_customer_is_masked():
    assert masked("Klient Zyta Lis (nr 88120034)") == f"Klient <OSOBA_1> (nr {CUSTOMER})"


@pytest.mark.parametrize(
    "number", ["12345 678", "881 200 34", "88 12 00 34", "123 45 67", "700123 45", "44712 29018"]
)
def test_a255_a_number_in_uneven_groups_is_masked_whole(number):
    assert masked(f"Nr klienta {number}, pilne") == f"Nr klienta {CUSTOMER}, pilne"


@pytest.mark.parametrize(
    "rest",
    [
        " 678 zł",
        " 100 sztuk",
        " 14 faktur",
        " 15 maja",
        " 230 V",
        " 12:30",
        " 10.05.2026",
        " 12 A",
        " 50%",
    ],
)
def test_a255_what_is_counted_after_a_number_is_no_part_of_it(rest):
    assert masked(f"Nr klienta 88120{rest}") == f"Nr klienta {CUSTOMER}{rest}"


def test_a255_a_phone_after_a_number_keeps_its_type():
    assert masked("Nr klienta 12345 600 700 800") == f"Nr klienta {CUSTOMER} <TELEFON_1>"
    assert masked("Klient (nr 600 700 800)") == "Klient (nr <TELEFON_1>)"
    assert masked("Klient ma numer 600700800") == "Klient ma numer <TELEFON_1>"


def test_a255_a_social_insurance_number_stays_a_pesel():
    assert masked("numer ubezpieczenia 50810112354") == "numer ubezpieczenia <PESEL_1>"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("umowy nr 44712 oraz 44713", "umowy nr <NR_UMOWY_1> oraz <NR_UMOWY_2>"),
        (
            "Klienci nr 88120, 88121 i 88122",
            "Klienci nr <NR_KLIENTA_1>, <NR_KLIENTA_2> i <NR_KLIENTA_3>",
        ),
        ("umowy nr 44712 i 12000 zł kaucji", "umowy nr <NR_UMOWY_1> i 12000 zł kaucji"),
        ("umowy nr 44712 i 12000 sztuk", "umowy nr <NR_UMOWY_1> i 12000 sztuk"),
        ("umowy nr 44712 i 120456 kopert", "umowy nr <NR_UMOWY_1> i 120456 kopert"),
        ("umowy nr 44712 i 2024", "umowy nr <NR_UMOWY_1> i 2024"),
        ("umowy nr 44712 oraz faktury 44713", "umowy nr <NR_UMOWY_1> oraz faktury 44713"),
    ],
)
def test_a255_every_number_of_a_list_is_masked_and_nothing_else(text, expected):
    assert masked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Umowa ma 12000 znaków",
        "Umowa ma numer strony 12045",
        "Umowa ma numer 3",
        "Umowa dotyczy pokoju nr 12045",
        "umowa o świadczenie usług w lokalu nr 12045",
        "Umowa jest, a faktura ma numer 12045678",
        "Klient (nr zamówienia 12045678)",
        "Klient (nr 1) prosi",
        "Klient (nr 2024/2025)",
        "Klient kupił produkt nr 12045678",
        "Pacjent ma numer pokoju 12045",
        "Client (id 12045) disconnected",
        "kod produktu: 88120034",
        "kod błędu klienta: 50012",
        "kod klienta: 12045 linii",
        "customer code: 12045 lines",
        "nr sprawy 12 05 2026",
    ],
)
def test_a255_ordinary_numbers_stay_readable(text):
    assert masked(text) == text


def test_a255_a_code_is_read_under_its_key():
    turn = MaskedTurn(RULES_ONLY)
    assert turn.mask_data({"kod_klienta": 88120034}) == {"kod_klienta": CUSTOMER}
    assert turn.mask_data({"kod_produktu": 88120035}) == {"kod_produktu": 88120035}


@pytest.mark.parametrize("piece", ["umowa o usług ", "12 ", "12345 ", "Klient A", "44712, "])
def test_a255_the_rules_are_read_in_linear_time(piece):
    def seconds(times):
        text = "umowa nr " + piece * times
        runs = []
        for _ in range(3):
            started = time.process_time()
            RegexGuard().detect(text, {"CONTRACT_NUMBER", "CUSTOMER_NUMBER"})
            runs.append(time.process_time() - started)
        return min(runs)

    assert seconds(8_000) < 16 * seconds(1_000) + 0.05
