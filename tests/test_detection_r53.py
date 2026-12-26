"""Round R53: customers under their keys, streets with no digits, "NINO", a number met twice."""

from __future__ import annotations

import json
import time

import pytest

from polanon import Anonymizer, MaskedTurn, default_guards, leaked_tokens

RULES_ONLY = Anonymizer(default_guards(with_ner=False))


def masked(text: str) -> str:
    return RULES_ONLY.anonymize_sync(text).anonymized


# ---------- A228: the number of a customer or a contract under its key ----------


@pytest.mark.parametrize(
    ("text", "value", "token"),
    [
        ('{"customer_id": 88120034}', "88120034", "<NR_KLIENTA_1>"),
        ('{"customerId": "88120034"}', "88120034", "<NR_KLIENTA_1>"),
        ('{"customer_number": "K-77412"}', "K-77412", "<NR_KLIENTA_1>"),
        ('{"client_no": "7741-B"}', "7741-B", "<NR_KLIENTA_1>"),
        ('{"patient_id": 40417723}', "40417723", "<NR_KLIENTA_1>"),
        ('{"id_klienta": 88120034}', "88120034", "<NR_KLIENTA_1>"),
        ('{"kundennummer": 33129904}', "33129904", "<NR_KLIENTA_1>"),
        ('{"contract_number": "NL/4417/26"}', "NL/4417/26", "<NR_UMOWY_1>"),
        ('{"contractId": 55173306}', "55173306", "<NR_UMOWY_1>"),
        ('{"policy_number": "PZ/7731/2025"}', "PZ/7731/2025", "<NR_UMOWY_1>"),
        ("customer_id = 88120034", "88120034", "<NR_KLIENTA_1>"),
        ("get_customer(customer_id=88120034, full=True)", "88120034", "<NR_KLIENTA_1>"),
        ("https://sklep.example/o?customer_id=88120034&p=2", "88120034", "<NR_KLIENTA_1>"),
        ("customer_id: 88120034", "88120034", "<NR_KLIENTA_1>"),
        ("nr_umowy: UM/4417/26", "UM/4417/26", "<NR_UMOWY_1>"),
        ("SELECT * FROM o WHERE customer_id = 88120034 AND x = 1", "88120034", "<NR_KLIENTA_1>"),
        ("id;customer_id;total\n1;88120034;15", "88120034", "<NR_KLIENTA_1>"),
        ("contract_no,grade,x\nUM/4417/26,5,1", "UM/4417/26", "<NR_UMOWY_1>"),
    ],
)
def test_a228_a_customer_and_a_contract_are_masked_under_their_key(text, value, token):
    assert masked(text) == text.replace(value, token)


@pytest.mark.parametrize(
    "text",
    [
        '{"request_id": 88120034, "session_id": "88120034", "id": 88120034}',
        '{"client_id": 118844177330021004, "member_id": 118844177330021005}',
        '{"user_id": 88120034, "policy_id": 88120035, "customer_group_id": 88120036}',
        '{"customer_id": 42, "customer_count": 88120034, "customer_number": 2025}',
        '{"customer_id": "8C1F0E2A-4B6D-4F0E-9A3C-5B7D9E1F2A3B"}',
        '{"customer_id": "cus_NffrFeUfNV2Hib", "contract_number": "2025-12-31"}',
        '{"customer_id": null, "contract_id": "string", "contract_number": ""}',
        "customer_id: 8c1f0e2a-4b6d-4f0e-9a3c-5b7d9e1f2a3b",
        "customer_id: int = 10000",
        "SELECT customer_id, count(*) FROM orders GROUP BY customer_id LIMIT 10000",
    ],
)
def test_a228_what_a_program_numbers_stays(text):
    assert masked(text) == text
    if text.startswith("{"):
        assert MaskedTurn(RULES_ONLY).mask_data(json.loads(text)) == json.loads(text)


def test_a228_a_tool_gets_its_customer_back():
    turn = MaskedTurn(RULES_ONLY)
    record = {"customer_id": "88120034", "contract_id": 55173306, "request_id": 66120034}
    sent = turn.mask_data(record)
    assert sent == {
        "customer_id": "<NR_KLIENTA_1>",
        "contract_id": "<NR_UMOWY_1>",
        "request_id": 66120034,
    }
    # A number comes back as a text, as one under "pesel" does.
    assert turn.restore_data(sent) == {**record, "contract_id": "55173306"}


def test_a228_a_password_is_not_cut_at_a_word_of_a_query():
    from polanon.guards import _tables

    text = "password = zielony AND niebieski"
    assert [text[one.start : one.end] for one in _tables.keyed(text)] == ["zielony AND niebieski"]


_NAMES = """
    dataUrodzenia data_ur birthday dateOfBirth dob geburtsdatum urodzony born nazwisko surname
    last_name familyName nachname pesel nr_krs nip dowod_osobisty dowód idCard identity_card
    paszport passport_no iban nrb nr_konta numer_rachunku account nr_karty cardNumber nr_rej
    tablice licence_plate kod_pocztowy postal_code postleitzahl zip plz ssn tax_no steuernummer
    ustid nhs_no nr_ewidencyjny nr_klienta numer_pacjenta nr_abonenta nr_licznika nr_umowy
    nr_polisy place_of_birth miejsce_urodzenia miasto miejscowość city town ort wohnort ulica
    street straße strasse adres address customer_id customer_no client_number member_nr
    patient_id subscriber_id student_id employee_id insured_no claim_number klient_id id_klienta
    id_pacjenta id_abonenta id_pracownika id_customer contract_id id_contract id_umowy
    contract_number policy_no agreement_no lease_no loan_number kundennummer mitgliedsnr
    patientennr versichertennr personalnummer vertragsnr policennummer
"""


def test_every_name_of_a_field_passes_the_first_look():
    """A name the first look stops is a value that goes out in clear."""
    from polanon.guards import _fields
    from polanon.guards._first_look import distinct_words

    names = _NAMES.split()
    names += ["last name", "Data urodzenia", "Miejsce urodzenia", "id card", "customer id"]
    for name in names:
        assert _fields.kind_of(name) is not None, name
        assert _fields._ANY_NAME.search(distinct_words(f"x {name.upper()} y")) is not None, name


@pytest.mark.parametrize("key", ["address", "home_address", "deliveryAddress"])
def test_a353_an_address_under_its_english_key_is_masked_with_no_other_field(key):
    assert masked(f'{{"{key}": "Lipowa 5"}}') == f'{{"{key}": "<ADRES_1>"}}'
