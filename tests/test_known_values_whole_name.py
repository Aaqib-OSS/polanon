"""A text sent again: a person's whole name is masked in whatever case it stands."""

from __future__ import annotations

import pytest

from polanon import Anonymizer, default_guards
from polanon.leaks import leaked_tokens
from polanon.pipeline import mask_known_values

MAPPING = {"<OSOBA_1>": "Piotr Wiśniewski", "<OSOBA_2>": "Anna Nowak"}


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("Umowa zawarta z Piotrem Wiśniewskim.", "Umowa zawarta z <OSOBA_1:narzędnik>."),
        ("List do Piotra Wiśniewskiego.", "List do <OSOBA_1:dopełniacz>."),
        ("Pismo wysłano Piotrowi Wiśniewskiemu.", "Pismo wysłano <OSOBA_1:celownik>."),
        ("Spotkanie z Anną Nowak.", "Spotkanie z <OSOBA_2:narzędnik>."),
        ("Wniosek Anny Nowak.", "Wniosek <OSOBA_2:dopełniacz>."),
        ("PIOTREM WIŚNIEWSKIM", "<OSOBA_1:narzędnik>"),
        ("z piotrem wiśniewskim", "z <OSOBA_1:narzędnik>"),
    ],
)
def test_a_whole_name_in_another_case_takes_the_persons_token_with_the_case(text, masked):
    assert mask_known_values(text, MAPPING) == masked


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("Piotr Wiśniewski podpisał.", "<OSOBA_1> podpisał."),
        ("Anna Nowak, Piotr Wiśniewski.", "<OSOBA_2>, <OSOBA_1>."),
        ("ANNA NOWAK", "<OSOBA_2>"),
    ],
)
def test_the_name_as_the_mapping_holds_it_takes_the_token_alone(text, masked):
    assert mask_known_values(text, MAPPING) == masked


def test_the_first_name_never_stays_beside_a_token_of_the_surname():
    masked = mask_known_values("Rozmowa z Piotrem Wiśniewskim i o Annie Nowak.", MAPPING)
    assert "Piotrem" not in masked
    assert "Annie" not in masked
    assert "nazwisko" not in masked


def test_a_surname_alone_is_still_the_surnames_token():
    assert (
        mask_known_values("Dzwonił pan Wiśniewski.", MAPPING) == "Dzwonił pan <OSOBA_1:nazwisko>."
    )
    assert (
        mask_known_values("Pismo do Wiśniewskiego.", MAPPING)
        == "Pismo do <OSOBA_1:nazwisko:dopełniacz>."
    )


def test_a_first_name_alone_has_no_forms_of_its_own():
    mapping = {"<OSOBA_1>": "Marek"}
    assert mask_known_values("Marka samochodu to Fiat.", mapping) == "Marka samochodu to Fiat."


def test_a_stable_token_carries_no_case():
    mapping = {"<OSOBA_862461131539>": "Piotr Wiśniewski"}
    assert (
        mask_known_values("Umowa zawarta z Piotrem Wiśniewskim.", mapping)
        == "Umowa zawarta z <OSOBA_862461131539>."
    )


def test_what_the_masking_wrote_is_what_the_known_values_write():
    text = "Umowa zawarta z Piotrem Wiśniewskim."
    result = Anonymizer(default_guards(with_ner=False)).anonymize_sync(text)
    assert result.anonymized == "Umowa zawarta z <OSOBA_1:narzędnik>."
    assert mask_known_values(text, result.mapping) == result.anonymized


def test_the_last_check_names_the_person_for_a_name_left_in_another_case():
    assert leaked_tokens("Umowa zawarta z Piotrem Wiśniewskim.", MAPPING) == ["<OSOBA_1>"]
    assert leaked_tokens("Umowa zawarta z <OSOBA_1:narzędnik>.", MAPPING) == []
