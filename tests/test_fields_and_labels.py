"""Values that only the name of their field or an inflected label tells apart: R18 of the audit.

Every group is one finding of docs/audyt/ZNALEZISKA.md, with the texts that must stay readable next
to those that must not. All data is made up; the PESEL belongs to nobody, being born in 2199.
"""

import pytest

from polanon import Anonymizer, default_guards

RULES = Anonymizer(default_guards(with_ner=False))

PESEL = "99451501236"  # the last digit is wrong on purpose
VALID_PESEL = "99451501235"


def masked(text: str) -> str:
    result = RULES.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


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
