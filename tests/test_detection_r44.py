"""What round R44 of the audit changed in the guards: A19, A20, A24-A27, A200, A202 and A216.

Each finding has the texts that were read wrong before it and, beside them, real values of the same
shape that must stay masked. Invented data only. The numbers are those of
``docs/audyt/ZNALEZISKA.md``.
"""

import hashlib
import uuid

import pytest

from polanon import Anonymizer, default_guards

ANONYMIZER = Anonymizer(default_guards(with_ner=False))


def masked(text):
    result = ANONYMIZER.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# --- A25: a range, a chapter, a mask of a subnet, a system and a size are no personal data ---


@pytest.mark.parametrize(
    "text",
    [
        "Zakres 10-200 sztuk.",
        "Zapraszamy 50-100 osób.",
        "Rabat 10-200% i 20-300 zł, plik 50-100 MB",
        "Windows 11 10-200 sztuk",
        "zgodnie z rozdziałem 1.2.3.4 umowy",
        "patrz pkt 2.1.3.4 oraz § 1.2.3.4",
        "w wersji 1.2.3.4 poprawiono",
        "maska 255.255.255.0, localhost 127.0.0.1",
        "maska 255.255.240.0, nasłuch 0.0.0.0:80",
        "Aleja Gwiazd 5 gwiazdek",
        "Mac Os X 10 działa.",
        "wymiary 12.345, 23.456",
        "Rozmiar (mm): 12.345, 23.456",
        "otwór 12.345, 23.456 mm",
    ],
)
def test_a25_a_number_of_another_kind_stays(text):
    assert masked(text) == text


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("Kod 10-200 Karlino", ["10-200", "Karlino"]),
        ("30-001 os. Kolorowe 5", ["30-001", "Kolorowe 5"]),
        ("30-001 m. Kraków", ["30-001"]),
        ("Długa 5, 00-238 Warszawa", ["Długa 5", "00-238", "Warszawa"]),
        ("serwer 10.0.0.7, brama 192.168.1.1", ["10.0.0.7", "192.168.1.1"]),
        ("logowanie z 255.255.255.7", ["255.255.255.7"]),
        ("punkt dostępowy 10.1.2.3", ["10.1.2.3"]),
        ("Aleja Gwiazd 5", ["Gwiazd 5"]),
        ("Aleja Gwiazd 15, gwiazdek brak", ["Gwiazd 15"]),
        ("os. Kolorowe 10", ["Kolorowe 10"]),
        ("dom: 50.0413, 21.9990", ["50.0413", "21.9990"]),
        ("50.0413, 21.9990 m. Karlino", ["50.0413", "21.9990"]),
    ],
)
def test_a25_a_real_address_is_still_masked(text, hidden):
    found = masked(text)
    assert not [value for value in hidden if value in found]


# --- A26: a product's code is no passport and its bar code no card ---


@pytest.mark.parametrize(
    "text",
    [
        "część SKU AB1234567",
        "nr kat. AB1234567, kod produktu: CD7654321",
        "EAN 5901234123457",
        "EAN: 4006381333931",  # a card's checksum would pass for one code in ten
        "towar 5901234123457 na stanie",
    ],
)
def test_a26_a_code_of_a_product_stays(text):
    assert masked(text) == text


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("Jan Kowalski, AB1234567, ważny do 2030 r.", "AB1234567"),
        ("SKU 77, paszport AB1234567", "AB1234567"),
        ("karta 4111111111111111", "4111111111111111"),
        ("zapłacono 4222222222222", "4222222222222"),  # a Visa of thirteen digits
        ("numer karty: 5901234123457", "5901234123457"),  # its label names it
    ],
)
def test_a26_a_passport_and_a_card_are_still_masked(text, hidden):
    assert hidden not in masked(text)


# --- A24: the digits inside a hash are no NIP, phone, PESEL or card ---


def test_a24_a_hash_and_a_uuid_are_left_whole():
    made = [
        *(hashlib.new(name, str(n).encode()).hexdigest() for n in range(300) for name in HASHES),
        *(str(uuid.uuid5(uuid.NAMESPACE_DNS, str(n))) for n in range(300)),
        *("abcdef0123456789abcdef", "ABCDEF0123456789ABCDEF"),
    ]
    text = "\n".join(f"commit {value}" for value in made)
    assert masked(text) == text


HASHES = ("md5", "sha1", "sha256")


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("nip0000123458", "0000123458"),
        ("tel601234567", "601234567"),
        ("a601234567b", "601234567"),  # shorter than any hash
        ("tel. 601234567 commit abcdef0123456789abcdef", "601234567"),
        ("IBAN DE89370400440532013000", "370400440532"),
        ("konto DE89370400440532013001", "370400440"),  # mistyped, after its label
        ("PESEL 99451501235 w abcdef0123456789abcdef", "99451501235"),
        ("hasło: abcdef0123456789abcdef", "abcdef0123456789abcdef"),
    ],
)
def test_a24_a_number_and_a_secret_outside_a_hash_are_masked(text, hidden):
    assert hidden not in masked(text)
