"""What a turn sends, what its last check sees and what comes back: R19 of the audit.

Every group is one finding of docs/audyt/ZNALEZISKA.md. All data is made up; the PESEL belongs to
nobody, being born in 2199, and nothing here reaches the network.
"""

import time

import pytest

from polanon import (
    Anonymizer,
    default_guards,
    leaked_tokens,
    mask_known_values,
)

RULES = Anonymizer(default_guards(with_ner=False))
PESEL = "99451501235"
COMPANY = 'Zakład "Wichura" Sp. z o.o.'
MAPPING = {
    "<OSOBA_1>": "Jan Wichrowski",
    "<OSOBA_2>": "Anna Nowak",
    "<PESEL_1>": PESEL,
    "<FIRMA_1>": COMPANY,
    "<TELEFON_1>": "+48 601 234 567",
    "<IBAN_1>": "PL61109010140000071219812874",
    "<DATA_URODZENIA_1>": "12.03.1985",
}


def turn(mapping=MAPPING, **options):
    return RULES.turn(mapping=mapping, **options)


# ---------- A29: a surname's form masked in one place is masked in every other ----------

FORMS = [
    ("Paweł Wróbel", "Wróbla", "Temat: Oferta Wróbla"),
    ("Paweł Wróbel", "Wróbla", "Załącznik nr 2 - Oświadczenie Wróbla"),
    ("Adam Kozieł", "Kozła", "Temat: Oferta Kozła"),
    ("Anna Duda", "Dudzie", "Temat: Oferta Dudzie"),
]


@pytest.mark.parametrize(("person", "form", "later"), FORMS)
def test_a29_a_form_masked_once_is_masked_in_the_whole_text(person, form, later):
    text = f"Umowę zawiera {person}. Proszę przekazać {form} aneks.\n{later}"
    result = RULES.anonymize_sync(text)
    assert form not in result.anonymized
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    assert form not in turn({}).mask(text)
    masked = RULES.mask_chunks(text.split("\n"))
    assert form not in " ".join(masked.texts)


def test_a29_a_form_beside_a_masked_name_is_masked():
    assert turn({}).mask("Pawłowi Wróblowi Wróbla").count("OSOBA") == 2


def test_a29_a_surname_s_form_in_lowercase_or_in_a_place_s_name_still_stays():
    text = "Umowę zawiera Adam Sowa. Widziałem sowę w Sowich Górach."
    assert turn({}).mask(text) == "Umowę zawiera <OSOBA_1>. Widziałem sowę w Sowich Górach."


# ---------- A62: the last check sees what the masking hides ----------


@pytest.mark.parametrize("surname", ["Wichrowski", "Kowalski", "Zieliński", "Wróbel"])
def test_a62_a_known_person_s_surname_alone_is_found_by_the_last_check(surname):
    known = {"<OSOBA_1>": f"Jan {surname}"}
    text = f"Dzwonił pan {surname}."
    masked = turn(known).mask(text)
    assert mask_known_values(text, known) == masked == "Dzwonił pan <OSOBA_1:nazwisko>."
    assert leaked_tokens({"messages": [{"content": text}]}, known) == ["<OSOBA_1>"]
    assert leaked_tokens(masked, known) == []


def test_a62_the_check_knows_the_cases_the_logins_and_the_handles_of_known_values():
    known = {"<OSOBA_1>": "Paweł Wróblewski", "<LINK_1>": "github.com/pwrobl77"}
    text = "Aneks dla Wróblewskiego, konto pwroblewski, profil pwrobl77."
    assert mask_known_values(text, known) == (
        "Aneks dla <OSOBA_1:nazwisko:dopełniacz>, konto <OSOBA_1>, profil <LINK_1>."
    )
    assert leaked_tokens(text, known) == ["<LINK_1>", "<OSOBA_1>"]
    assert mask_known_values("Aneks dla Wróbla.", {"<OSOBA_1>": "Paweł Wróbel"}) == (
        "Aneks dla <OSOBA_1:nazwisko:dopełniacz>."
    )


def test_a62_a_stable_token_takes_no_case_in_text_masked_again():
    known = {"<OSOBA_123456789012>": "Jan Wichrowski"}
    assert mask_known_values("Pan Wichrowski.", known) == "Pan <OSOBA_123456789012>."


def test_a62_masked_text_raises_no_alarm():
    """A form is read beside a token as the masking read it beside the value."""
    text = "Umowa: Pawłowi Wróblowi Wróbla, Anna Duda. Zima z Adamem Zimą, Lis i Piotr Lis."
    result = RULES.anonymize_sync(text)
    assert leaked_tokens(result.anonymized, result.mapping) == []


# ---------- A39: a long word of many hyphens ----------


@pytest.mark.parametrize("run", ["Aa-", "Aa'"])
def test_a39_a_word_of_many_parts_is_read_in_linear_time(run):
    def seconds(length):
        text = (run * length)[:length]
        return min(_timed(lambda: RULES.anonymize_sync(text)) for _ in range(2))

    assert seconds(16_000) < 0.05 + 3 * seconds(8_000)


def _timed(call):
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def test_a39_a_street_of_several_parts_is_still_an_address():
    text = "Konstancin-Jeziorna-Długa 5, 00-238 Warszawa"
    assert "Długa" not in turn({}).mask(text)
