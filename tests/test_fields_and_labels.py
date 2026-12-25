"""Values that only the name of their field or an inflected label tells apart: R18 of the audit.

Every group is one finding of docs/audyt/ZNALEZISKA.md, with the texts that must stay readable next
to those that must not. All data is made up; the PESEL belongs to nobody, being born in 2199.
"""

import pytest

from polanon import Anonymizer, default_guards
from polanon.guards.names_pl import PersonNameGuard, surname_forms

RULES = Anonymizer(default_guards(with_ner=False))

PESEL = "99451501236"  # the last digit is wrong on purpose
VALID_PESEL = "99451501235"


def masked(text: str) -> str:
    result = RULES.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# ---------- A13: a surname in a field of its own ----------


@pytest.mark.parametrize("surname", ["Żółw", "Kowalski", "Nowak", "Marzec", "Noga", "Nowak-Lis"])
@pytest.mark.parametrize(
    "text",
    [
        '{{"imie": "Szczepan", "nazwisko": "{}"}}',
        '{{"firstName":"Szczepan","lastName":"{}"}}',
        "imie;nazwisko;kwota\nSzczepan;{};100",
        "| Imię | Nazwisko |\n|---|---|\n| Szczepan | {} |",
        "Imię: Szczepan\nNazwisko: {}",
        'Klient(imie="Szczepan", nazwisko="{}")',
        "Nazwisko: {} PESEL: brak",
    ],
)
def test_a13_a_surname_in_its_own_field_is_masked(text, surname):
    assert surname not in masked(text.format(surname))


@pytest.mark.parametrize(
    "text",
    ["Nazwisko: pole wymagane", "Nazwisko: Brak", "Nazwisko: Proszę podać", "surname = None"],
)
def test_a13_a_remark_in_the_field_is_no_surname(text):
    assert masked(text) == text


# ---------- A17, A18: the cases of a surname, and capitals ----------


@pytest.mark.parametrize(
    ("surname", "forms"),
    [
        ("Dąb", {"Dęba", "Dębowi", "Dębem"}),
        ("Gołąb", {"Gołębia", "Gołębiowi", "Gołębiem", "Gołębiu"}),
        ("Marzec", {"Marca", "Marcowi", "Marcem", "Marcu"}),
        ("Kwiecień", {"Kwietnia", "Kwietniowi", "Kwietniem", "Kwietniu"}),
        ("Biały", {"Białego", "Białemu"}),
        ("Linde", {"Lindego", "Lindemu", "Lindem"}),
        ("Gwóźdź", {"Gwoździa", "Gwoździowi"}),
    ],
)
def test_a17_a_surname_is_masked_in_the_cases_its_stem_changes_in(surname, forms):
    assert forms <= set(surname_forms(surname))
    for form in forms:
        assert form not in masked(f"Podpisał Szczepan {surname}. Potem {form} nie zastano.")


@pytest.mark.parametrize(
    ("text", "person"),
    [
        ("UMOWA DLA SZCZEPANA ŻÓŁWIA Z RADOMIA", "SZCZEPANA ŻÓŁWIA"),
        ("ROZMAWIANO Z SZCZEPANEM GOŁĘBIEM O UMOWIE", "SZCZEPANEM GOŁĘBIEM"),
        ("KOPIĘ WYSŁANO SZCZEPANOWI SROCE POCZTĄ", "SZCZEPANOWI SROCE"),
        ("POPROSZONO SZCZEPANA BIAŁEGO O PODPIS", "SZCZEPANA BIAŁEGO"),
        ("WCZORAJ SZCZEPAN ŻÓŁW ODEBRAŁ KLUCZE", "SZCZEPAN ŻÓŁW"),
    ],
)
def test_a18_a_surname_in_capitals_is_masked_in_every_case(text, person):
    spans = PersonNameGuard().detect(text, {"PERSON"})
    assert [text[span.start : span.end] for span in spans] == [person]


@pytest.mark.parametrize(
    ("text", "person"),
    [
        ("ANNA PROSI O FAKTURĘ", "ANNA"),
        ("DLA JANA FAKTURA NR 5", "JANA"),
        ("WYŚLIJ JANOWI UMOWĘ I ANEKS", "JANOWI"),
        ("OD JANA PRZYSZŁA PACZKA", "JANA"),
        ("PAWEŁ TERAZ PRACUJE ZDALNIE", "PAWEŁ"),
        ("SPRAWDŹ Z ANNĄ STAN KASY", "ANNĄ"),
        ("wyślij Kasi PDF z umową", "Kasi"),
    ],
)
def test_a18_a_word_after_a_first_name_in_capitals_stays(text, person):
    spans = PersonNameGuard().detect(text, {"PERSON"})
    assert [text[span.start : span.end] for span in spans] == [person]


# ---------- A21: keys and passwords ----------


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("pass: Zima2026!", "Zima2026!"),
        ("Hasło do poczty to Zima2026!", "Zima2026!"),
        ("hasło brzmi Zima2026!", "Zima2026!"),
        ("curl -u admin:Zima2026! http://x.example", "Zima2026!"),
        ("npm_" + "aB3" * 12, "aB3" * 12),
        ("hf_" + "aB3" * 11, "aB3" * 11),
        ("ASIA" + "ABCD" * 4, "ABCD" * 4),
        ("AccountKey=" + "abcd1234" * 4 + "==;", "abcd1234" * 4),
        ("kod BLIK: 123456", "123456"),
    ],
)
def test_a21_a_key_or_a_password_is_masked(text, secret):
    assert secret not in masked(text)


@pytest.mark.parametrize(
    "text",
    [
        "Hasło do poczty to podstawa bezpieczeństwa.",
        "hasło jest wymagane od 2026-05-31",
        "Pass: 12 tests, fail: 0",
        "BLIK 123456 zł",
        'curl -u "$USER:$PASS" https://x.example',
        "npm_config_registry i hf_hub_download",
    ],
)
def test_a21_a_sentence_about_a_password_stays(text):
    assert masked(text) == text
