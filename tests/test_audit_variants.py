"""Inputs nobody had tried on the repairs of the audit: the same finding, written another way.

Each test fails on the code before it, with invented data only. The numbers are those of
``docs/audyt/ZNALEZISKA.md``.
"""

import pytest

from polanon import Anonymizer, default_guards

ANONYMIZER = Anonymizer(default_guards(with_ner=False))


def masked(text):
    result = ANONYMIZER.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


# --- A169: a surname's form at the end of a line ---


@pytest.mark.parametrize(
    ("name", "form"),
    [("Paweł Wróbel", "Wróblem"), ("Paweł Wróbel", "Wróbla"), ("Adam Duda", "Dudy")],
)
@pytest.mark.parametrize("end", ["\n", "\r\n", " \n", "\n\n", "\n  "])
@pytest.mark.parametrize("following", ["Umowa", "Załącznik nr 2", "Prezes"])
def test_a169_a_surname_that_ends_a_line_is_masked(name, form, end, following):
    out = masked(f"Klient: {name}. Pismo, potem {form}{end}{following} w teczce.")
    assert form not in out
    assert following in out


def test_a169_a_surname_that_ends_a_line_is_masked_far_into_a_text():
    text = "Klient: Paweł Wróbel.\n" + "Pismo  wysłano.\n" * 300 + "Potem z Wróblem\nUmowa"
    assert "Wróblem" not in masked(text)


@pytest.mark.parametrize("place", ["Sowie Góry", "Sowie  Góry"])
def test_a169_a_place_on_one_line_stays(place):
    assert "Sowie" in masked(f"Klient: Adam Sowa. Jedziemy w {place} jutro.")
