"""What a turn sends, what its last check sees and what comes back: R19 of the audit.

Every group is one finding of docs/audyt/ZNALEZISKA.md. All data is made up; the PESEL belongs to
nobody, being born in 2199, and nothing here reaches the network.
"""

import time

import pytest

from polanon import (
    Anonymizer,
    default_guards,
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
