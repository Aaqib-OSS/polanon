"""A phone grouped as another country writes it is one after words that say so, and only there."""

import pytest

from polanon import Anonymizer, default_guards
from polanon.guards._called_numbers import called_numbers

RULES_ONLY = Anonymizer(default_guards(with_ner=False))


def masked(text: str) -> str:
    return RULES_ONLY.anonymize_sync(text).anonymized


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("Proszę o kontakt pod numerem telefonu 0123.45678901.", "0123.45678901"),
        ("Można też zadzwonić pod numer (123).4567890 w godzinach pracy.", "(123).4567890"),
        ("Potwierdzenie wyślemy SMS-em na numer 0123 45678901.", "0123 45678901"),
        ("Jesteśmy dostępni telefonicznie: 01234 567890.", "01234 567890"),
        ("Numer telefonu kontaktowego: 01.23-45 67 89.", "01.23-45 67 89"),
        ("Podaj numer telefonu (0123 45678901) i adres.", "0123 45678901"),
        ("Telefon kontaktowy to 0012.34-567-8901, a adres poniżej.", "0012.34-567-8901"),
        ("Wczoraj miałem telefon od +1-23-456-7890 w tej sprawie.", "+1-23-456-7890"),
        ("Zgłoszenia przyjmujemy pod numerem 0-800 123 456.", "0-800 123 456"),
        ("Please call our support line at (12).3456.7890 today.", "(12).3456.7890"),
        ("You can reach us at 0123 45678901 after six.", "0123 45678901"),
        ("Contact: 012 345.6789", "012 345.6789"),
        ("ID 12\\nTelefon kontaktowy: 00123.45-678-9012", "00123.45-678-9012"),
    ],
)
def test_a_number_after_words_for_a_phone_is_masked_whatever_its_groups(text, number):
    """A dot between the groups, a prefix in brackets and groups of other lengths went out in
    clear: no rule reads them as a phone without the words before them."""
    assert masked(text) == text.replace(number, "<TELEFON_1>")


@pytest.mark.parametrize(
    "text",
    [
        # A date and its time, an amount, a count.
        "rozmowa telefoniczna 12.05.2026 10:30",
        "rozmowa telefoniczna 12.05.2026 r.",
        "telefon za 2 500 000 zł",
        "telefon 1 299,00 zł",
        "call me at 5 pm on 12.05.2026",
        "Kontakt: 12 osób, 2024-01-15",
        # Too short for a phone of any country, or too long.
        "zadzwoń pod 112",
        "przelew na numer 02 1090 2590 0000 0001 2345 6789",
    ],
)
def test_what_follows_the_words_and_is_no_phone_is_not_read_as_one(text):
    assert list(called_numbers(text, {"PHONE"})) == []


@pytest.mark.parametrize(
    "text",
    [
        # After "pod numerem" a register's entry stands as well: it opens as no phone does, or
        # has no groups.
        "Spółka zarejestrowana pod numerem 0000123456.",
        "Sprawa prowadzona pod numerem 1234-567 890.",
        "Kontakt: 1234-567 8901",
    ],
)
def test_after_words_any_number_follows_only_what_opens_as_a_phone_is_one(text):
    assert list(called_numbers(text, {"PHONE"})) == []


def test_the_rule_is_off_with_phones_off():
    assert list(called_numbers("telefonicznie: 01234 567890", {"PESEL"})) == []
