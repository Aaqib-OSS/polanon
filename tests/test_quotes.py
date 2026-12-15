"""Quotation marks around a name stay in the text, outside the name and its token.

Every name here is invented.
"""

import pytest

from polanon import (
    Anonymizer,
    CompanyGuard,
    DenylistGuard,
    MockJudge,
    Pseudonyms,
    RegexGuard,
    default_guards,
)
from polanon._detection import detect
from polanon._quotes import QUOTATION_MARKS, bare_name, unquoted, without_quotes
from polanon.guards.base import Guard
from polanon.policy import ENTITY_TYPES
from polanon.types import Span

ALL = set(ENTITY_TYPES)


class PhraseGuard(Guard):
    """Flags fixed phrases, marks included, the way the language model flags a quoted name."""

    name = "spacy_ner"

    def __init__(self, entity_type: str, *phrases: str, source: str = "spacy_ner") -> None:
        self.entity_type = entity_type
        self.phrases = phrases
        self.source = source

    def detect(self, text: str, enabled: set[str]) -> list[Span]:
        if self.entity_type not in enabled:
            return []
        spans = []
        for phrase in self.phrases:
            start = text.find(phrase)
            while start != -1:
                spans.append(Span(start, start + len(phrase), self.entity_type, 0.85, self.source))
                start = text.find(phrase, start + 1)
        return spans


# ---------- reading a name ----------


@pytest.mark.parametrize(
    ("found", "name"),
    [
        # A mark the model read with the name, its other half outside the detection.
        ("„Sąd Rejonowy", "Sąd Rejonowy"),
        ("I Wydział Cywilny”", "I Wydział Cywilny"),
        ("“Sąd Apelacyjny w Gdańsku", "Sąd Apelacyjny w Gdańsku"),
        ("Prokuratura Okręgowa w Krakowie’", "Prokuratura Okręgowa w Krakowie"),
        ("Sąd „", "Sąd"),
        # A pair around the whole name, in every way a text writes one.
        ("„Kowalski i Wspólnicy”", "Kowalski i Wspólnicy"),
        ("„Sąd Apelacyjny w Gdańsku“", "Sąd Apelacyjny w Gdańsku"),
        ("“Zorzabud”", "Zorzabud"),
        ("”Zorzabud”", "Zorzabud"),
        ("»Prokuratury Rejonowej w Rzeszowie«", "Prokuratury Rejonowej w Rzeszowie"),
        ("«Sądu Okręgowego w Krakowie»", "Sądu Okręgowego w Krakowie"),
        ("‚Urzędzie Skarbowym w Rzeszowie’", "Urzędzie Skarbowym w Rzeszowie"),
        ("‚Zorzabud‘", "Zorzabud"),
        ("‘Zorzabud’", "Zorzabud"),
        ("‹Zorzabud›", "Zorzabud"),
        ("›Zorzabud‹", "Zorzabud"),
        ('"Zorzabud"', "Zorzabud"),
        ("'Zorzabud'", "Zorzabud"),
        # Spaces between a mark and the name go with the mark.
        ("„ Zorzabud ”", "Zorzabud"),
        ('" Zorzabud "', "Zorzabud"),
        # One pair inside another, and a pair around a name that holds one.
        ("«„Zorzabud”»", "Zorzabud"),
        ("„Teatr «Bajka»”", "Teatr «Bajka»"),
        # A mark left without its other half next to a pair that has both.
        ("„ABC” Sp. z o.o.”", "„ABC” Sp. z o.o."),
        ("„Sąd i „Urząd”", "Sąd i „Urząd”"),
        # An apostrophe between two letters is no quotation mark.
        ("'O'Brien i Syn'", "O'Brien i Syn"),
        ("O'Brien'", "O'Brien"),
        ("„Harry’ego”", "Harry’ego"),
    ],
)
def test_a_mark_with_nothing_to_pair_with_inside_the_name_is_cut_off(found, name):
    start, end = bare_name(found, 0, len(found))
    assert found[start:end] == name
    assert unquoted(found) == name


@pytest.mark.parametrize(
    "name",
    [
        "Sąd Rejonowy w Rzeszowie",
        "„ABC” Sp. z o.o.",
        "Przedsiębiorstwo Handlowe „Zorza” Sp. z o.o.",
        "Spółdzielnia Mieszkaniowa „Zorza”",
        "Spółka ”Zorza”",
        "„Bajka” i „Zorza”",
        'Jan "Janek" Kowalski',
        "Jan Kowalski ‚Janek’",
        "O'Brien",
        "Harry’ego",
        "Zorza” Sp. z o.o.",
    ],
)
def test_a_name_keeps_the_marks_that_pair_inside_it(name):
    assert bare_name(name, 0, len(name)) == (0, len(name))
    assert unquoted(name) == name


@pytest.mark.parametrize("marks", ["”", "„", "„”", "« »", '""', "'"])
def test_marks_alone_name_nothing(marks):
    start, end = bare_name(marks, 0, len(marks))
    assert start == end
    assert unquoted(marks) == ""


def test_a_name_is_read_where_it_stands_in_a_longer_text():
    text = "Pismo do sądu „Sąd Rejonowy, I Wydział Cywilny”."
    first = text.index("„")
    assert text[slice(*bare_name(text, first, text.index(",")))] == "Sąd Rejonowy"
    last = text.index("”") + 1
    assert text[slice(*bare_name(text, text.index("I Wydział"), last))] == "I Wydział Cywilny"
    assert bare_name(text, 0, 0) == (0, 0)


def test_nothing_but_marks_and_spaces_is_ever_cut():
    """However the marks stand, what is cut holds no letter and no digit."""
    for found in ("„A”", "„A", "A”", "„ A ”", "'A'", "«„A”»", "„A” B”", "” A „"):
        start, end = bare_name(found, 0, len(found))
        cut = found[:start] + found[end:]
        assert all(char in QUOTATION_MARKS or char.isspace() for char in cut)
        assert "A" in found[start:end]


# ---------- which detections are names ----------


def test_only_names_lose_their_marks():
    text = "„Zorzabud” „Jan Kowalski” „Rzeszów” „jedyny dentysta w mieście”"
    spans = [
        Span(0, 10, "ORG", 0.85, "spacy_ner"),
        Span(11, 25, "PERSON", 0.85, "spacy_ner"),
        Span(26, 35, "LOCATION", 0.85, "spacy_ner"),
        Span(36, 63, "OTHER", 0.5, "judge"),
    ]
    assert [text[s.start : s.end] for s in without_quotes(spans, text)] == [
        "Zorzabud",
        "Jan Kowalski",
        "Rzeszów",
        "jedyny dentysta w mieście",
    ]


@pytest.mark.parametrize(
    ("entity_type", "source"),
    [
        ("SECRET", "secrets"),  # a passphrase may open and close with a mark
        ("ADDRESS", "regex_pl"),
        ("CASE_NUMBER", "regex_pl"),
        ("EMPLOYEE_ID", "custom"),  # a custom type says nothing of what its values are
        ("ORG", "denylist"),  # what somebody asked to mask, letter for letter
        ("PERSON", "mapping_store"),  # what an index holds a token for
    ],
)
def test_anything_else_stays_as_its_guard_found_it(entity_type, source):
    text = "„Zorzabud”"
    spans = [Span(0, len(text), entity_type, 0.9, source)]
    assert without_quotes(spans, text) == spans


def test_a_detection_of_marks_alone_is_dropped_and_the_rest_come_back_as_they_are():
    text = "” Zorzabud „Rzeszów”"
    mark = Span(0, 1, "LOCATION", 0.85, "spacy_ner")
    company = Span(2, 10, "ORG", 0.85, "spacy_ner")
    town = Span(11, 20, "LOCATION", 0.85, "spacy_ner")
    kept = without_quotes([mark, company, town], text)
    assert kept[0] is company
    assert kept[1] == Span(12, 19, "LOCATION", 0.85, "spacy_ner")
    assert len(kept) == 2


# ---------- the pipeline ----------


def test_a_quoted_company_is_masked_without_its_marks_wherever_it_stands():
    """With the marks in its value, the name's next occurrence went to the model as written."""
    text = "Fakturę wystawiła firma „Zorzabud”. Zorzabud nie odpowiada na wezwania."
    result = Anonymizer([PhraseGuard("ORG", "„Zorzabud”")]).anonymize_sync(text)
    assert result.anonymized == (
        "Fakturę wystawiła firma „<FIRMA_1>”. <FIRMA_1> nie odpowiada na wezwania."
    )
    assert result.mapping == {"<FIRMA_1>": "Zorzabud"}
    assert [text[s.start : s.end] for s in result.spans] == ["Zorzabud", "Zorzabud"]


@pytest.mark.parametrize(
    ("text", "found", "expected"),
    [
        ("Mieszka w „Nowej Wsi”.", "„Nowej Wsi”", "Mieszka w „<FIRMA_1>”."),
        ("Mieszka w »Nowej Wsi«.", "»Nowej Wsi«", "Mieszka w »<FIRMA_1>«."),
        ("Mieszka w ‚Nowej Wsi’.", "‚Nowej Wsi’", "Mieszka w ‚<FIRMA_1>’."),
        ("Mieszka w „Nowej Wsi”.", "„Nowej Wsi", "Mieszka w „<FIRMA_1>”."),
        ("Mieszka w „Nowej Wsi”.", "Nowej Wsi”", "Mieszka w „<FIRMA_1>”."),
        ("Mieszka w 'Nowej Wsi'.", "'Nowej Wsi'", "Mieszka w '<FIRMA_1>'."),
    ],
)
def test_no_quotation_mark_goes_into_a_token(text, found, expected):
    result = Anonymizer([PhraseGuard("ORG", found)]).anonymize_sync(text)
    assert result.anonymized == expected
    assert result.mapping == {"<FIRMA_1>": "Nowej Wsi"}
    assert Anonymizer.restore(result.anonymized, result.mapping) == text


def test_a_company_in_quotation_marks_is_masked_whole_without_them():
    """The rules find the name by its legal form; the model's span brings the marks."""
    text = "Umowę podpisała „Kowalski i Wspólnicy sp. z o.o.” z siedzibą w Rzeszowie."
    model = PhraseGuard("ORG", "„Kowalski i Wspólnicy sp. z o.o.”")
    result = Anonymizer([CompanyGuard(), model]).anonymize_sync(text)
    assert result.anonymized == "Umowę podpisała „<FIRMA_1>” z siedzibą w Rzeszowie."
    assert result.mapping == {"<FIRMA_1>": "Kowalski i Wspólnicy sp. z o.o."}


def test_a_name_the_rules_read_with_its_marks_keeps_them():
    text = "Przedsiębiorstwo Handlowe „Zorza” Sp. z o.o. zalega z zapłatą."
    result = Anonymizer([CompanyGuard()]).anonymize_sync(text)
    assert result.mapping == {"<FIRMA_1>": "Przedsiębiorstwo Handlowe „Zorza” Sp. z o.o."}


def test_what_the_denylist_names_is_masked_with_the_marks_it_was_given():
    text = "Projekt „Zorza” rusza w maju."
    result = Anonymizer([DenylistGuard(["„Zorza”"])]).anonymize_sync(text)
    assert result.anonymized == "Projekt <FIRMA_1> rusza w maju."
    assert result.mapping == {"<FIRMA_1>": "„Zorza”"}


def test_marks_written_as_escapes_stay_outside_the_token_too():
    r"""A tool's JSON writes „ as "„"; the guards read the mark, and so does this."""
    text = r'{"note": "Fakturę wystawiła „Zorzabud”."}'
    result = Anonymizer([PhraseGuard("ORG", "„Zorzabud”")]).anonymize_sync(text)
    assert result.anonymized == (r'{"note": "Fakturę wystawiła „<FIRMA_1>”."}')
    assert result.mapping == {"<FIRMA_1>": "Zorzabud"}


def test_a_guard_reviews_its_spans_as_it_found_them():
    """The ML filter and the arbiter look their spans up by where they found them."""
    text = "Mieszka w „Nowej Wsi”."
    seen: list[list[Span]] = []

    class Reviewing(PhraseGuard):
        def _review(self, text: str, spans: list[Span], others: list[Span]) -> list[Span]:
            seen.append(spans)
            return spans

    guard = Reviewing("LOCATION", "„Nowej Wsi”")
    detected = detect(text, None, ALL, [guard])
    assert [text[s.start : s.end] for s in seen[0]] == ["„Nowej Wsi”"]
    assert [text[s.start : s.end] for s in detected] == ["Nowej Wsi"]


async def test_a_judge_s_finding_quoted_with_its_marks_is_the_name_between_them():
    text = "Fakturę wystawiła firma „Zorzabud”. Zorzabud nie odpowiada na wezwania."
    judge = MockJudge({"„Zorzabud”": "ORG"})
    result = await Anonymizer([RegexGuard()], judge=judge).anonymize(text)
    assert result.anonymized == (
        "Fakturę wystawiła firma „<FIRMA_1>”. <FIRMA_1> nie odpowiada na wezwania."
    )
    assert result.mapping == {"<FIRMA_1>": "Zorzabud"}
    assert result.judge_hits == 2


async def test_a_judge_s_finding_of_marks_around_a_letter_or_two_is_too_short_to_mask():
    judge = MockJudge({"„w”": "OTHER"})
    result = await Anonymizer([RegexGuard()], judge=judge).anonymize("Spółka „w” likwidacji.")
    assert result.anonymized == "Spółka „w” likwidacji."
    assert result.judge_hits == 0


def test_with_stable_tokens_a_quoted_name_gets_the_token_of_the_name():
    """One company, one token: in a document that quotes it and in a question that does not."""
    stable = Pseudonyms(bytes(range(32)))
    document = Anonymizer([PhraseGuard("ORG", "„Zorzabud”")], pseudonyms=stable)
    question = Anonymizer([PhraseGuard("ORG", "Zorzabud")], pseudonyms=stable)
    quoted = document.anonymize_sync("Fakturę wystawiła firma „Zorzabud”.")
    bare = question.anonymize_sync("Co z fakturą od firmy Zorzabud?")
    assert quoted.mapping == bare.mapping
    assert len(bare.mapping) == 1


def test_the_sweep_reports_a_quoted_name_without_its_marks():
    answer = "Proszę zapytać w „Nowej Wsi”."
    report = Anonymizer([PhraseGuard("LOCATION", "„Nowej Wsi”")]).sweep(answer, {})
    assert [answer[s.start : s.end] for s in report.new_spans] == ["Nowej Wsi"]


# ---------- with the Polish model ----------


def _model_available() -> bool:
    try:
        import spacy

        spacy.load("pl_core_news_md")
    except (ImportError, OSError):
        return False
    return True


needs_model = pytest.mark.skipif(not _model_available(), reason="pl_core_news_md is not installed")


@pytest.fixture(scope="module")
def polish():
    return default_guards()


@pytest.mark.slow
@needs_model
def test_the_polish_model_masks_a_quoted_company_wherever_it_stands(polish):
    text = "Fakturę wystawiła firma „Zorzabud”. Zorzabud nie odpowiada na wezwania."
    result = Anonymizer(polish).anonymize_sync(text)
    assert result.anonymized == (
        "Fakturę wystawiła firma „<FIRMA_1>”. <FIRMA_1> nie odpowiada na wezwania."
    )
    assert result.mapping == {"<FIRMA_1>": "Zorzabud"}


@pytest.mark.slow
@needs_model
@pytest.mark.parametrize(
    "text",
    [
        "Pismo kieruję do sądu „Sąd Rejonowy, I Wydział Cywilny”.",
        "Fakturę wystawiła firma „Zorzabud”. Zorzabud nie odpowiada na wezwania.",
        "Umowę podpisała „Kowalski i Wspólnicy sp. z o.o.” z siedzibą w Rzeszowie.",
        "Umowę podpisała »Kowalski i Wspólnicy sp. z o.o.« z siedzibą w Rzeszowie.",
        "Przedsiębiorstwo Handlowe „Zorza” Sp. z o.o. zalega z zapłatą.",
        "Spółdzielnia Mieszkaniowa „Zorza” w Rzeszowie odpowiedziała.",
        "Świadek zeznał: „Wyszedł z nim Zbigniew Kowalski”.",
        "Ktoś podpisał się jako „Jan Kowalski”.",
        "Ktoś podpisał się jako ‚Jan Kowalski’.",
        "Pojechali do „Rzeszowa” i wrócili.",
        "Mieszka w miejscowości „Nowa Wieś”.",
        "Wyrok wydał “Sąd Apelacyjny w Gdańsku”, a nie „Sąd Okręgowy w Gdańsku“.",
        'Pani "Anna Kowalska" mieszka w "Rzeszowie".',
    ],
)
@pytest.mark.parametrize("mode", ["readable", "masked"])
def test_with_the_polish_model_a_token_never_takes_a_mark_from_around_its_name(polish, text, mode):
    """A value holds a quotation mark only with the one it pairs with: „Zorza” inside a name."""
    result = Anonymizer(polish, institutions=mode).anonymize_sync(text)
    for value in result.mapping.values():
        assert unquoted(value) == value
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
