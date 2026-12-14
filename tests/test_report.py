"""The replacement report: what the masking replaced, for data-protection records."""

import codecs
import csv
import io
import json
import os
import re
import stat
from pathlib import Path

import pytest

from polanon import CASED_TOKEN_PATTERN, Anonymizer, RegexGuard, default_guards
from polanon.__main__ import main
from polanon.report import FIELDS, Replacement, ReplacementReport, replacement_report

SIGNED = (
    "Umowę podpisał Jan Kowalski. Przelew dla Janowi Kowalskiemu wysłano, a Jan Kowalski "
    "potwierdził. Tel. +48 600 100 200, mail jan.kowalski@example.com, PESEL 50810112354."
)


@pytest.fixture(scope="module")
def anonymizer():
    return Anonymizer(default_guards(with_ner=False))


@pytest.fixture(scope="module")
def signed(anonymizer):
    return anonymizer.anonymize_sync(SIGNED)


def test_every_token_has_a_row_with_its_type_original_and_count(signed):
    assert "<OSOBA_1:celownik>" in signed.anonymized
    assert list(replacement_report(signed)) == [
        Replacement("<OSOBA_1>", "PERSON", "Jan Kowalski", 3),
        Replacement("<TELEFON_1>", "PHONE", "+48 600 100 200", 1),
        Replacement("<EMAIL_1>", "EMAIL", "jan.kowalski@example.com", 1),
        Replacement("<PESEL_1>", "PESEL", "50810112354", 1),
    ]


def test_a_token_with_a_case_counts_toward_the_token_it_declines():
    mapping = {"<OSOBA_1>": "Jan Kowalski", "<OSOBA_2>": "Anna Nowak"}
    answer = (
        "Szanowny Panie <OSOBA_1:wołacz>, wniosek <OSOBA_1:dopełniacz> i <OSOBA_1> "
        "przyjęto; <OSOBA_2:celownik> wysłano kopię. [OSOBA_2] to tekst, <OSOBA_3> nie istnieje."
    )
    counts = {row.token: row.occurrences for row in replacement_report(mapping, answer)}
    assert counts == {"<OSOBA_1>": 3, "<OSOBA_2>": 1}


def test_a_token_the_text_does_not_hold_counts_zero():
    report = replacement_report({"<OSOBA_1>": "Jan Kowalski"}, "Nikogo tu nie ma.")
    assert [row.occurrences for row in report] == [0]


def test_a_mapping_without_masked_text_counts_nothing():
    report = replacement_report({"<OSOBA_1>": "Jan Kowalski"})
    assert [row.occurrences for row in report] == [None]
    assert report.to_csv().splitlines()[1] == "<OSOBA_1>,PERSON,Jan Kowalski,"
    assert json.loads(report.to_json())[0]["occurrences"] is None


def test_a_result_counts_in_other_masked_text_when_given_one(signed):
    report = replacement_report(signed, "Odpowiedź dla <OSOBA_1:celownik>.")
    assert {row.token: row.occurrences for row in report}["<OSOBA_1>"] == 1
    assert {row.token: row.occurrences for row in report}["<PESEL_1>"] == 0


def test_a_placeholder_the_caller_wrote_has_no_row(anonymizer):
    result = anonymizer.anonymize_sync("Wyślij to <PESEL_1> i Annie Nowak.")
    assert result.mapping["<PESEL_1>"] == "<PESEL_1>"
    assert [row.token for row in replacement_report(result)] == ["<OSOBA_1>"]


def test_the_rows_follow_the_mapping():
    mapping = {"<PESEL_1>": "50810112354", "<OSOBA_2>": "Anna Nowak", "<OSOBA_1>": "Jan Kowalski"}
    assert [row.token for row in replacement_report(mapping)] == list(mapping)


def test_a_custom_type_is_named_by_its_label_and_a_stranger_is_unknown():
    mapping = {
        "<EMPLOYEE_ID_1>": "EMP-11111",
        "<OSOBA_482193047556>": "Jan Kowalski",
        "nie-token": "coś",
    }
    report = replacement_report(mapping, "<EMPLOYEE_ID_1> i <OSOBA_482193047556:celownik>")
    assert [(row.entity_type, row.occurrences) for row in report] == [
        ("EMPLOYEE_ID", 1),
        ("PERSON", 1),
        ("UNKNOWN", 0),
    ]


def test_the_csv_reads_back_as_the_rows(signed):
    report = replacement_report(signed)
    rows = list(csv.reader(io.StringIO(report.to_csv())))
    assert rows[0] == list(FIELDS)
    assert rows[1] == ["<OSOBA_1>", "PERSON", "Jan Kowalski", "3"]
    assert rows[4] == ["<PESEL_1>", "PESEL", "50810112354", "1"]
    assert len(rows) == len(report) + 1


def test_a_value_a_spreadsheet_would_run_is_written_as_text():
    mapping = {
        "<TELEFON_1>": "+48 600 100 200",
        "<SEKRET_1>": "=HYPERLINK(A2)",
        "<SEKRET_2>": "@SUMA(1)",
        "<SEKRET_3>": "-1+2",
        "<OSOBA_1>": 'Łukasz Wiśniewski, "Łukasz"',
    }
    report = replacement_report(mapping)
    cells = [row[2] for row in csv.reader(io.StringIO(report.to_csv()))][1:]
    assert cells == [
        "'+48 600 100 200",
        "'=HYPERLINK(A2)",
        "'@SUMA(1)",
        "'-1+2",
        'Łukasz Wiśniewski, "Łukasz"',
    ]
    assert [row["original"] for row in json.loads(report.to_json())] == list(mapping.values())


def test_the_json_holds_every_row_exactly(signed):
    report = replacement_report(signed)
    assert json.loads(report.to_json()) == [
        {
            "token": row.token,
            "entity_type": row.entity_type,
            "original": row.original,
            "occurrences": row.occurrences,
        }
        for row in report
    ]
    assert "Jan Kowalski" in report.to_json()


def test_a_report_counts_and_iterates_its_rows():
    report = ReplacementReport((Replacement("<OSOBA_1>", "PERSON", "Jan Kowalski", 2),))
    assert len(report) == 1
    assert next(iter(report)).original == "Jan Kowalski"


@pytest.mark.parametrize("given", ["<OSOBA_1>", ["<OSOBA_1>"], None])
def test_anything_but_a_result_or_a_mapping_is_refused(given):
    with pytest.raises(TypeError):
        replacement_report(given)


def test_a_mapping_of_anything_but_text_is_refused():
    with pytest.raises(TypeError) as raised:
        replacement_report({"<OSOBA_1>": ["Jan Kowalski"]})
    assert "Jan Kowalski" not in str(raised.value)


def test_a_report_from_rules_alone_has_no_names_the_rules_miss():
    """The report lists the mapping; what the guards missed is in neither."""
    result = Anonymizer([RegexGuard()]).anonymize_sync("Jan Kowalski, PESEL 50810112354")
    assert [row.token for row in replacement_report(result)] == ["<PESEL_1>"]


# A surname written alone, which the mapping holds under its person's token.

LONE = (
    "Umowę podpisał Jan Kowalski. Kowalskiemu przekazano klucze, a Jan Kowalski potwierdził odbiór."
)


def test_a_surname_written_alone_is_a_person_with_a_row_of_its_own(anonymizer):
    result = anonymizer.anonymize_sync(LONE)
    assert result.anonymized == (
        "Umowę podpisał <OSOBA_1>. <OSOBA_1:nazwisko:celownik> przekazano klucze, a <OSOBA_1> "
        "potwierdził odbiór."
    )
    assert list(replacement_report(result)) == [
        Replacement("<OSOBA_1>", "PERSON", "Jan Kowalski", 2),
        Replacement("<OSOBA_1:nazwisko:celownik>", "PERSON", "Kowalskiemu", 1),
    ]
    assert replacement_report(result).to_csv().splitlines()[2] == (
        "<OSOBA_1:nazwisko:celownik>,PERSON,Kowalskiemu,1"
    )


def test_a_surname_s_token_counts_where_restoring_takes_its_value_from():
    """The mapping's own key where it holds the token, in any spelling; the person's otherwise."""
    mapping = {"<OSOBA_1>": "Jan Kowalski", "<OSOBA_1:nazwisko:celownik>": "Kowalskiemu"}
    answer = (
        "Klucze przekazano <OSOBA_1:nazwisko:celownik>, a <OSOBA_1:NAZWISKO:Celownik> umowę. "
        "Zaprosiliśmy <OSOBA_1:nazwisko:biernik>; <OSOBA_1:nazwisko> potwierdził. "
        "<OSOBA_2:nazwisko:celownik> nic nie wysłano."
    )
    assert Anonymizer.restore(answer, mapping) == (
        "Klucze przekazano Kowalskiemu, a Kowalskiemu umowę. Zaprosiliśmy Kowalskiego; Kowalski "
        "potwierdził. <OSOBA_2:nazwisko:celownik> nic nie wysłano."
    )
    counts = {row.token: row.occurrences for row in replacement_report(mapping, answer)}
    assert counts == {"<OSOBA_1>": 2, "<OSOBA_1:nazwisko:celownik>": 2}


def test_a_surname_the_mapping_holds_twice_counts_under_the_token_each_text_wrote(anonymizer):
    """Ewa Wójcik's "Wójcik" is hers until Katarzyna Wójcik joins; then it takes its own token."""
    first = anonymizer.anonymize_sync("Dzwoniła Ewa Wójcik. Wójcik oddzwoni jutro.")
    second = anonymizer.anonymize_sync(
        "Dzwoniła Katarzyna Wójcik. Wójcik nie było w biurze.", mapping=first.mapping
    )
    masked = f"{first.anonymized} {second.anonymized}"
    assert [
        (row.token, row.entity_type, row.original, row.occurrences)
        for row in replacement_report(second.mapping, masked)
    ] == [
        ("<OSOBA_1>", "PERSON", "Ewa Wójcik", 1),
        ("<OSOBA_1:nazwisko>", "PERSON", "Wójcik", 1),
        ("<OSOBA_2>", "PERSON", "Katarzyna Wójcik", 1),
        ("<OSOBA_3>", "PERSON", "Wójcik", 1),
    ]


@pytest.mark.parametrize("text", [SIGNED, LONE])
def test_the_counts_add_up_to_the_tokens_restoring_replaces(anonymizer, text):
    result = anonymizer.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    tokens = len(re.findall(CASED_TOKEN_PATTERN, result.anonymized))
    assert sum(row.occurrences or 0 for row in replacement_report(result)) == tokens


# The command line.

TEXT = "Jan Kowalski, PESEL 50810112354, tel. +48 600 100 200"


def _read_csv(path):
    raw = path.read_bytes()
    assert raw.startswith(codecs.BOM_UTF8)  # which Excel needs to read the Polish letters
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))


def test_report_as_csv_matches_the_mapping(tmp_path, capsys):
    mapping_path, report_path = tmp_path / "mapping.json", tmp_path / "zamiany.csv"
    assert main([TEXT, "--mapping", str(mapping_path), "--report", str(report_path)]) == 0
    masked = capsys.readouterr().out.strip()
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    rows = _read_csv(report_path)
    assert rows[0] == list(FIELDS)
    assert {token: original.removeprefix("'") for token, _, original, _ in rows[1:]} == mapping
    for token, entity_type, _, count in rows[1:]:
        assert int(count) == masked.count(token)
        assert entity_type in {"PERSON", "PESEL", "PHONE"}


def test_report_as_json_for_a_name_ending_in_json(tmp_path, capsys):
    report_path = tmp_path / "zamiany.JSON"
    assert main([TEXT, "--report", str(report_path)]) == 0
    mapping = json.loads(capsys.readouterr().err)
    rows = json.loads(report_path.read_text(encoding="utf-8"))
    assert {row["token"]: row["original"] for row in rows} == mapping
    assert {row["token"]: row["occurrences"] for row in rows} == dict.fromkeys(mapping, 1)


def test_report_with_restore_counts_the_tokens_of_the_answer(tmp_path, capsys):
    mapping_path, report_path = tmp_path / "mapping.json", tmp_path / "odpowiedz.json"
    mapping_path.write_text(
        json.dumps({"<OSOBA_1>": "Jan Kowalski", "<PESEL_1>": "50810112354"}), encoding="utf-8"
    )
    answer = "Szanowny Panie <OSOBA_1:wołacz>, <OSOBA_1> ma PESEL <PESEL_1>."
    args = [answer, "--restore", "--mapping", str(mapping_path), "--report", str(report_path)]
    assert main(args) == 0
    assert "Janie Kowalski" in capsys.readouterr().out
    rows = json.loads(report_path.read_text(encoding="utf-8"))
    assert {row["token"]: row["occurrences"] for row in rows} == {"<OSOBA_1>": 2, "<PESEL_1>": 1}


def test_report_from_the_command_line_gives_a_surname_written_alone_its_own_row(tmp_path, capsys):
    mapping_path, report_path = tmp_path / "mapping.json", tmp_path / "zamiany.csv"
    assert main([LONE, "--mapping", str(mapping_path), "--report", str(report_path)]) == 0
    masked = capsys.readouterr().out.strip()
    rows = _read_csv(report_path)
    assert rows[1:] == [
        ["<OSOBA_1>", "PERSON", "Jan Kowalski", "2"],
        ["<OSOBA_1:nazwisko:celownik>", "PERSON", "Kowalskiemu", "1"],
    ]
    for token, _, _, count in rows[1:]:
        assert int(count) == masked.count(token)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    assert mapping == {token: original for token, _, original, _ in rows[1:]}


def test_report_with_restore_counts_a_surname_s_token_where_restoring_takes_it_from(
    tmp_path, capsys
):
    mapping_path, report_path = tmp_path / "mapping.json", tmp_path / "odpowiedz.json"
    mapping = {"<OSOBA_1>": "Jan Kowalski", "<OSOBA_1:nazwisko:celownik>": "Kowalskiemu"}
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
    answer = "Klucze przekazano <OSOBA_1:nazwisko:celownik>; <OSOBA_1:nazwisko:biernik> zaproszono."
    args = [answer, "--restore", "--mapping", str(mapping_path), "--report", str(report_path)]
    assert main(args) == 0
    assert capsys.readouterr().out.strip() == (
        "Klucze przekazano Kowalskiemu; Kowalskiego zaproszono."
    )
    rows = json.loads(report_path.read_text(encoding="utf-8"))
    assert [(row["token"], row["entity_type"], row["occurrences"]) for row in rows] == [
        ("<OSOBA_1>", "PERSON", 1),
        ("<OSOBA_1:nazwisko:celownik>", "PERSON", 1),
    ]


def test_a_report_that_cannot_be_written_prints_no_masked_text(tmp_path, capsys):
    report_path = tmp_path / "missing" / "zamiany.csv"
    assert main([TEXT, "--report", str(report_path)]) == 2
    captured = capsys.readouterr()
    assert f"cannot write {report_path}" in captured.err
    assert captured.out == ""


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_the_report_is_readable_by_its_owner_only(tmp_path):
    report_path = tmp_path / "zamiany.csv"
    report_path.write_text("stary raport", encoding="utf-8")
    report_path.chmod(0o644)
    assert main([TEXT, "--report", str(report_path)]) == 0
    assert stat.S_IMODE(report_path.stat().st_mode) == 0o600


def test_a_report_that_cannot_be_written_restores_nothing(tmp_path, capsys):
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps({"<OSOBA_1>": "Jan Kowalski"}), encoding="utf-8")
    report_path = tmp_path / "missing" / "odpowiedz.csv"
    args = ["<OSOBA_1>", "--restore", "--mapping", str(mapping_path), "--report", str(report_path)]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert f"cannot write {report_path}" in captured.err
    assert captured.out == ""


# The example in both READMEs, run as written.

ROOT = Path(__file__).resolve().parent.parent
README_SECTION = {
    "README.md": "## Keeping the mapping: a key file and a report",
    "README.pl.md": "## Przechowywanie mapowania: plik klucza i raport",
}


def _readme_examples(name):
    """The Python blocks of the section on the report in one of the READMEs, as written there."""
    text = (ROOT / name).read_text(encoding="utf-8")
    section = text[text.index(README_SECTION[name]) :].split("\n## ", 1)[0]
    return [block.split("\n```", 1)[0] for block in section.split("```python\n")[1:]]


@pytest.mark.parametrize("name", sorted(README_SECTION))
def test_the_report_example_in_the_readme_runs_as_written(name, signed, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {"result": signed}
    code = _readme_examples(name)[1]
    exec(compile(code, name, "exec"), namespace)  # noqa: S102 - the README's own code
    assert namespace["report"] == replacement_report(signed)
    rows = _read_csv(tmp_path / "zamiany.csv")
    assert rows[1] == ["<OSOBA_1>", "PERSON", "Jan Kowalski", "3"]
