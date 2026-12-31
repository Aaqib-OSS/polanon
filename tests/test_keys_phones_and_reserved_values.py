"""Keys joined to another word, a phone of North America, and values that are nobody's."""

import time

import pytest

from polanon import Anonymizer, default_guards

RULES_ONLY = Anonymizer(default_guards(with_ner=False))


def masked(text: str) -> str:
    return RULES_ONLY.anonymize_sync(text).anonymized


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        # After "_", which "\b" takes for the middle of a word.
        ("Deploy: STAGING_sk_live_9fQ2mZ7xK1vB4nT8", "sk_live_9fQ2mZ7xK1vB4nT8"),
        ("old_ghp_Zx81kQm20vTr57LpWn93sYbH", "ghp_Zx81kQm20vTr57LpWn93sYbH"),
        ("prod_AKIAQ7ZT3MNB5KXW9RLC", "AKIAQ7ZT3MNB5KXW9RLC"),
        # With "_" inside, cut short, or with "-" as other providers write them.
        ("used sk_test_acme_shop_77b2 today", "sk_test_acme_shop_77b2"),
        ("starts sk_live_4k2 there", "sk_live_4k2"),
        ("log: AKIAQ7ZT3MNB", "AKIAQ7ZT3MNB"),
        ("sk-lf-1b2c3d4e-55aa-4b1c-9f00", "sk-lf-1b2c3d4e-55aa-4b1c-9f00"),
        # A JWT without a signature.
        (
            "got eyJhbGciOiJub25lIn0.eyJ1aWQiOjQyfQ. back",
            "eyJhbGciOiJub25lIn0.eyJ1aWQiOjQyfQ.",
        ),
        # Written in pieces.
        ('k = "ghp_" + "Zx81kQm20vTr57LpWn93sYbH"', 'ghp_" + "Zx81kQm20vTr57LpWn93sYbH'),
        ("OLD_sk + _test + _acme_shop_qq", "OLD_sk + _test + _acme_shop_qq"),
        # After its name.
        ("AWS_ACCESS_KEY_ID=ZQ-notreal-0042", "ZQ-notreal-0042"),
        ('{"accessKeyId": "zq-notreal-0042"}', "zq-notreal-0042"),
        ("the API key is acme_tok_5521_ql", "acme_tok_5521_ql"),
        ("secret key: acme_tok_5521_ql.", "acme_tok_5521_ql"),
        ("klucz API acme_tok_5521_ql", "acme_tok_5521_ql"),
        ("token acme_tok_5521_ql expired", "acme_tok_5521_ql"),
        ("passphrase=korale_morele", "korale_morele"),
    ],
)
def test_a_key_is_masked_wherever_it_starts_and_however_it_is_named(text, secret):
    assert masked(text) == text.replace(secret, "<SEKRET_1>")


@pytest.mark.parametrize(
    "text",
    [
        "Keys start with sk_live_ or sk_test_, as sk_live_key does.",
        'class="sk-folding-cube-container-wide"',
        "The API key format is documented, and the token bucket-algorithm too.",
        "The API key 2026-01-15T10:30:00 was rotated.",
        "Set AWS_ACCESS_KEY_ID in your shell.",
        "sum: 415 + 555 + 133",
    ],
)
def test_what_only_speaks_of_a_key_stays(text):
    assert masked(text) == text


@pytest.mark.parametrize(
    "number", ["415-555-0133", "415.555.0133", "(415) 555-0133", "1-415-555-0133"]
)
def test_a_north_american_phone_needs_no_label(number):
    assert masked(f"ring {number} ext 7") == "ring <TELEFON_1> ext 7"
    assert masked(f"callback={number}") == "callback=<TELEFON_1>"


@pytest.mark.parametrize(
    "text",
    [
        "Zamówienie nr 415-555-0133 wysłano.",
        "order_id=415-555-0133",
        "part number 415-555-0133",
        "a range of 115-555-0133",
        "1/415-555-0133",
    ],
)
def test_the_same_groups_are_no_phone_after_the_name_of_something_else(text):
    assert masked(text) == text


def test_a_nip_in_the_groups_of_a_north_american_phone_is_still_a_nip():
    assert masked("Firma 526-300-0000.") == "Firma <NIP_1>."


@pytest.mark.parametrize(
    "text",
    [
        "a filler 000-000-0000 in the form",
        "000 000 000",
        "(000) 000-0000",
        "000-00-0000",
        "MAC 00:00:00:00:00:00",
        "docs use 192.0.2.44, 198.51.100.7 and 203.0.113.250",
        "semver 11.22.33.44 is out",
        "version: 11.22.33.44",
        "Liczba pi to 3.1415926535.",
    ],
)
def test_what_is_nobodys_stays(text):
    assert masked(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mail user@example.pl", "Mail <EMAIL_1>"),
        ("Mail user@example.com", "Mail <EMAIL_1>"),
        ("Mail jan.testowy@example.com", "Mail <EMAIL_1>"),
        ("Mail user@mail.example.com", "Mail <EMAIL_1>"),
        ("host 203.0.114.9", "host <IP_1>"),
        ("release 11.22.33.44", "release <IP_1>"),
        ("build 11.22.33.44", "build <IP_1>"),
        ("firmware 11.22.33.44", "firmware <IP_1>"),
        ("tel. 000 000 001", "tel. <TELEFON_1>"),
        ("1.5260001246 Firma", "1.<NIP_1> Firma"),
    ],
)
def test_what_is_next_to_them_is_masked(text, expected):
    assert masked(text) == expected


KEYS = [
    "ghp_Zx81kQm20vTr57LpWn93sYbH",
    "sk-proj-Ab3dEf6hIj9kLm2nOp5qRs8tUv",
    "sk_live_9fQ2mZ7xK1vB4nT8",
    "xoxb-12345-67890-AbCdEfGhIj",
    "AKIAQ7ZT3MNB5KXW9RLC",
]


@pytest.mark.parametrize("invisible", ["\u200b", "&#8203;", "\u00ad", "\u2060"])
@pytest.mark.parametrize("key", KEYS)
def test_an_invisible_character_anywhere_inside_a_key_does_not_cut_it(key, invisible):
    for at in range(1, len(key)):
        assert masked(f"token: {key[:at]}{invisible}{key[at:]}") == "token: <SEKRET_1>"


def test_a_zero_width_space_between_two_words_is_still_a_space():
    assert masked("Pan Jan\u200bKowalski, PESEL 50810112354") == "Pan <OSOBA_1>, PESEL <PESEL_1>"


@pytest.mark.parametrize(
    "piece", ["token=", "a+", "a + ", "sk-", "sk_live_", "AKIA", "eyJ-", "eyJaaaaaaaa.", "a\u200bA"]
)
def test_the_new_rules_read_a_long_run_in_linear_time(piece):
    from polanon.guards.secrets import SecretsGuard

    text = piece * (200_000 // len(piece)) + "!"
    start = time.perf_counter()
    SecretsGuard().detect(text, {"SECRET"})
    assert time.perf_counter() - start < 10
