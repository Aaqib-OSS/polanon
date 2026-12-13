"""Leaks polanon leaves in public annotated texts: what a stage-2 judge is measured and trained on.

Every text of the public sets below is masked by ``Anonymizer(default_guards())``, the Polish spaCy
model and its ML filter included, as a library user gets it. What the auditor sees is that masked
text. Every annotated value of the kinds polanon masks (a person, a place, an address, a company, an
identifier, a contact) that is still in the clear in it, whole or in part, is a leak the auditor
should name; a text with none is a negative. One line per text goes to
``~/.cache/polanon/judge/leaks.jsonl``, in the masked text's coordinates:

- ``masked``: the text as polanon sends it;
- ``leaks``: what is still in the clear, one entry per piece left of a value: its place, its text,
  the value's kind (``type``) and the judge's type for it (``judge_type``), whether nothing of the
  value was masked (``whole``), and ``short`` when the piece has fewer than three letters or
  digits, which no judge can name (``judge/parsing.py`` drops a finding that short), or is a
  piece of an identifier with fewer than four, which tells nothing;
- ``other``: annotated values outside those kinds still in the clear, such as a date, an age, a
  country or an institution in KPWr. A finding over one is neither a hit nor a false alarm;
- ``keep``: what the data says must stay readable (pl-pii-bench's public offices). A finding over
  one is a false alarm.

A piece made only of words that name no one ("ul.", "gmina", "dr", "Sp. z o.o.") is no leak: a
street masked after its "ul." leaves nothing identifying.

The parts keep the measurement honest, and follow ml_filter_data.py's:

- OpenPII's Polish rows (CC-BY-4.0), shuffled with run_external.py's seed: dev (the first 1,000),
  test (the next 1,000, the benchmark's), train (the next 6,000) and final (the last 1,290);
- KPWr (CC-BY-3.0): its train-tune file split by document into train, dev and final, and its test
  file as test. Read are people, cities, streets and companies, as run_external.py reads them;
- pl-pii-bench (CC-BY-4.0, for evaluation only): test.

The judge trains on train, is tuned on dev, is measured on test, and final is kept for a last
measurement once. polanon's ML filter and arbiter learned OpenPII's train part and KPWr's train
documents, so polanon leaks less there than on data it never saw.

    python benchmarks/judge_data.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_filter_data import kpwr_part, openpii_part
from run_external import (
    CHECKSUMS,
    KPWR_TYPES,
    OPENPII_TYPES,
    SEED,
    kpwr_sentence,
    kpwr_sentences,
    openpii_rows,
)

from polanon import Anonymizer, default_guards
from polanon.policy import CASED_TOKEN_PATTERN
from polanon.types import AnonymizationResult

PL_PII_BENCH = "extra/pl-pii-bench.jsonl"

#: pl-pii-bench's labels as the kinds reported here.
PLPII_TYPES = {
    "PERSON": "PERSON",
    "ORG": "ORG",
    "LOC": "LOCATION",
    "POSTAL": "POSTAL_CODE",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "PESEL": "PESEL",
    "NIP": "NIP",
    "REGON": "REGON",
    "IBAN": "IBAN",
    "DOWOD": "PL_ID",
    "PASSPORT": "PASSPORT",
    "DRIVING_LICENSE": "DRIVING_LICENCE",
    "PAYMENT_CARD": "CREDIT_CARD",
    "VEHICLE_PLATE": "PLATE",
    "VIN": "VIN",
    "DOB": "BIRTH_DATE",
}
#: KPWr's kinds, as KPWR_TYPES names them, in this file's vocabulary.
KPWR_KINDS = {"PERSON": "PERSON", "CITY": "LOCATION", "STREET": "ADDRESS", "COMPANY": "ORG"}
#: The judge's four types (judge/prompt.py) for each kind.
JUDGE_TYPES = {
    "PERSON": "PERSON",
    "LOCATION": "LOCATION",
    "ADDRESS": "LOCATION",
    "POSTAL_CODE": "LOCATION",
    "ORG": "ORG",
}
#: Words that name no one: what is left of a value whose name was masked is no leak when it is
#: made of these alone. Compared in lower case without dots.
NAMELESS = frozenset(
    {
        "ul", "ulica", "ulicy", "al", "aleja", "alei", "pl", "plac", "placu", "os", "osiedle",
        "rondo", "skwer", "park", "rynek", "bulw", "gmina", "gminy", "gm", "powiat", "powiatu",
        "pow", "woj", "województwo", "województwa", "dr", "prof", "mgr", "inż", "hab", "lek",
        "pan", "pani", "pana", "panu", "panią", "panem", "państwo", "nr", "numer", "m", "lok",
        "lokal", "mieszk", "sp", "z", "o", "oo", "zoo", "sa", "spółka", "spółki", "akcyjna",
        "jawna", "komandytowa", "cywilna", "j", "sj", "sc", "oddział", "oddziale", "polska",
        "polsce", "i", "w", "we", "na", "im", "św", "świętego", "ks", "księdza", "gen",
        "generała", "marszałka", "płk", "pułkownika", "kardynała", "króla", "st", "prawo",
        "jazdy", "pesel", "nip", "regon", "dowód", "dowodu", "paszport", "paszportu", "konto",
        "konta", "iban", "tel", "telefon", "email", "e", "mail", "adres",
    }
)  # fmt: skip
#: Shortest piece a judge can name: judge/parsing.py's MIN_FINDING_CHARS.
SHORTEST = 3
#: Shortest piece of an identifier or a contact that tells anything: "PL7" left of an IBAN
#: whose digits were masked does not.
SHORTEST_NUMBER = 4

_TOKEN = re.compile(CASED_TOKEN_PATTERN)
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Value:
    """One annotated value in the original text: in scope (a leak if left), other, or keep."""

    start: int
    end: int
    kind: str
    role: str  # "leak" | "other" | "keep"
    checksum: str | None = None  # "valid" | "invalid" for identifiers with a checksum


# ---------- the texts ----------


def openpii_texts(data: Path) -> Iterator[tuple[str, str, str, str, list[Value]]]:
    """Yield (source, part, id, text, values) for OpenPII's Polish rows."""
    rows = openpii_rows(data)
    random.Random(SEED).shuffle(rows)  # noqa: S311 - the benchmark's fixed sample, not a secret
    for index, row in enumerate(rows):
        values = []
        for mask in row["privacy_mask"]:
            kind = OPENPII_TYPES.get(mask["label"])
            if kind is None:
                values.append(Value(mask["start"], mask["end"], mask["label"], "other"))
                continue
            checksum = None
            if kind in CHECKSUMS:
                checksum = "valid" if CHECKSUMS[kind](mask["value"]) else "invalid"
            values.append(Value(mask["start"], mask["end"], kind, "leak", checksum))
        yield "openpii", openpii_part(index), row["uid"], row["source_text"], values


def kpwr_texts(data: Path) -> Iterator[tuple[str, str, str, str, list[Value]]]:
    """Yield (source, part, id, text, values) for KPWr's sentences, both files."""
    for split in ("train", "test"):
        numbers: dict[str, int] = {}
        for index, sentence in enumerate(kpwr_sentences(data, split)):
            number = numbers.setdefault(sentence["doc"], len(numbers))
            part = kpwr_part(number) if split == "train" else "test"
            text, names = kpwr_sentence(sentence, None)
            values = []
            for name in names:
                read = KPWR_TYPES.get(name.entity_type)
                kind = KPWR_KINDS[read] if read else name.entity_type
                values.append(Value(name.start, name.end, kind, "leak" if read else "other"))
            yield "kpwr", part, f"{split}/{sentence['doc']}/{index}", text, values


def plpii_texts(data: Path) -> Iterator[tuple[str, str, str, str, list[Value]]]:
    """Yield (source, part, id, text, values) for pl-pii-bench, every text in the test part.

    Its inflection lane is one line per sentence, the line itself the one value.
    """
    path = data / PL_PII_BENCH
    for index, line in enumerate(path.open(encoding="utf-8")):
        row = json.loads(line)
        entities = row.get("entities", [row])
        values = []
        for entity in entities:
            kind = PLPII_TYPES[entity["label"]]
            role = "keep" if entity.get("protection") == "keep" else "leak"
            checksum = None
            if kind in CHECKSUMS:
                value = row["text"][int(entity["start"]) : int(entity["end"])]
                checksum = "valid" if CHECKSUMS[kind](value) else "invalid"
            values.append(Value(int(entity["start"]), int(entity["end"]), kind, role, checksum))
        name = row.get("doc_id") or f"{row['entity_id']}/{row['case']}"
        yield "plpii", "test", f"{index}/{name}", row["text"], values


# ---------- what is left in the clear ----------


def masked_positions(text: str, result: AnonymizationResult) -> list[int | None]:
    """For each character of `text`, its position in the masked text, None where it was masked.

    Raises:
        ValueError: when the masked text is not the original with its spans replaced by tokens.
    """
    masked = result.anonymized
    positions: list[int | None] = [None] * len(text)
    here, there = 0, 0
    for span in sorted(result.spans, key=lambda s: s.start):
        if span.start < here:
            raise ValueError("overlapping spans")
        piece = text[here : span.start]
        if masked[there : there + len(piece)] != piece:
            raise ValueError("the masked text differs outside the spans")
        for offset in range(len(piece)):
            positions[here + offset] = there + offset
        there += len(piece)
        token = _TOKEN.match(masked, there)
        if token is None:
            raise ValueError("no token where a span was")
        there, here = token.end(), span.end
    rest = text[here:]
    if masked[there:] != rest:
        raise ValueError("the masked text differs after the last span")
    for offset in range(len(rest)):
        positions[here + offset] = there + offset
    return positions


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """The range without what is neither a letter nor a digit at its edges."""
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return start, end


def _nameless(piece: str) -> bool:
    """Whether a piece is made only of words that name no one."""
    words = _WORD.findall(piece.lower().replace(".", " "))
    return all(word in NAMELESS or (word.isdigit() and len(word) <= 1) for word in words)


def pieces_left(
    text: str, value: Value, positions: list[int | None]
) -> tuple[list[tuple[int, int]], bool]:
    """The value's pieces still in the clear, in original coordinates, and whether it is whole.

    A piece is a run of characters no span covers, trimmed to letters and digits. Whole means no
    letter or digit of the value was masked.
    """
    pieces = []
    start = None
    for index in range(value.start, value.end + 1):
        clear = index < value.end and positions[index] is not None
        if clear and start is None:
            start = index
        elif not clear and start is not None:
            a, b = _trimmed(text, start, index)
            if a < b:
                pieces.append((a, b))
            start = None
    whole = all(
        positions[i] is not None for i in range(value.start, value.end) if text[i].isalnum()
    )
    return pieces, whole


def record(
    source: str, part: str, ident: str, text: str, values: list[Value], result: AnonymizationResult
) -> dict[str, Any]:
    """One line of the dataset: the masked text and what is still in the clear in it."""
    positions = masked_positions(text, result)
    masked = result.anonymized
    leaks, other, keep = [], [], []
    in_scope = masked_whole = 0
    for value in values:
        pieces, whole = pieces_left(text, value, positions)
        if value.role == "leak":
            in_scope += 1
            pieces = [p for p in pieces if not _nameless(text[p[0] : p[1]])]
            if not pieces:
                masked_whole += 1
        for a, b in pieces:
            start, end = positions[a], positions[b - 1]
            assert start is not None
            assert end is not None
            entry: dict[str, Any] = {
                "start": start,
                "end": end + 1,
                "text": masked[start : end + 1],
            }
            if value.role == "leak":
                letters = sum(c.isalnum() for c in text[a:b])
                judge_type = JUDGE_TYPES.get(value.kind, "OTHER")
                shortest = SHORTEST_NUMBER if judge_type == "OTHER" and not whole else SHORTEST
                entry |= {
                    "type": value.kind,
                    "judge_type": judge_type,
                    "whole": whole,
                    "short": letters < shortest,
                    "value": text[value.start : value.end],
                }
                if value.checksum:
                    entry["checksum"] = value.checksum
                leaks.append(entry)
            else:
                entry["type"] = value.kind
                (other if value.role == "other" else keep).append(entry)
    return {
        "source": source,
        "part": part,
        "id": ident,
        "masked": masked,
        "values": in_scope,
        "masked_whole": masked_whole,
        "leaks": leaks,
        "other": other,
        "keep": keep,
    }


# ---------- summary ----------


def summary(lines: list[dict[str, Any]]) -> None:
    """Print texts, leaks and their kinds per source and part, as markdown."""
    print("| Source | Part | Texts | With a leak | Negatives | Values | Leaks | Whole | Short |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    groups: dict[tuple[str, str], Counter[str]] = {}
    kinds: dict[str, Counter[str]] = {}
    for line in lines:
        c = groups.setdefault((line["source"], line["part"]), Counter())
        c["texts"] += 1
        c["values"] += line["values"]
        reachable = [leak for leak in line["leaks"] if not leak["short"]]
        c["with a leak" if reachable else "negatives"] += 1
        c["leaks"] += len(line["leaks"])
        c["whole"] += sum(leak["whole"] for leak in line["leaks"])
        c["short"] += sum(leak["short"] for leak in line["leaks"])
        for leak in line["leaks"]:
            kind = leak["type"] + (f" ({leak['checksum']})" if "checksum" in leak else "")
            kinds.setdefault(line["source"], Counter())[kind] += 1
    for (source, part), c in sorted(groups.items()):
        print(
            f"| {source} | {part} | {c['texts']} | {c['with a leak']} | {c['negatives']} | "
            f"{c['values']} | {c['leaks']} | {c['whole']} | {c['short']} |"
        )
    print("\nLeaks by kind, every part:\n")
    for source, counter in sorted(kinds.items()):
        listed = ", ".join(f"{kind} {n}" for kind, n in counter.most_common())
        print(f"- {source}: {listed}")


def main() -> int:
    """Mask every text, write the dataset and print its summary."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache/polanon/benchmarks")
    parser.add_argument("--out", type=Path, default=Path.home() / ".cache/polanon/judge")
    parser.add_argument("--limit", type=int, default=0, help="texts per source, for a quick try")
    parser.add_argument("--summary", action="store_true", help="only summarise the written data")
    args = parser.parse_args()
    path = args.out / "leaks.jsonl"
    if args.summary:
        summary([json.loads(line) for line in path.open(encoding="utf-8")])
        return 0

    anonymizer = Anonymizer(default_guards())
    lines: list[dict[str, Any]] = []
    failed: Counter[str] = Counter()
    started = time.perf_counter()
    for texts in (openpii_texts(args.data), kpwr_texts(args.data), plpii_texts(args.data)):
        for count, (source, part, ident, text, values) in enumerate(texts, 1):
            if args.limit and count > args.limit:
                break
            result = anonymizer.anonymize_sync(text)
            try:
                lines.append(record(source, part, ident, text, values, result))
            except ValueError as error:
                failed[f"{source}: {error}"] += 1
            if len(lines) % 2000 == 0:
                print(f"{len(lines)} texts, {time.perf_counter() - started:.0f} s", file=sys.stderr)
    args.out.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for line in lines:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{len(lines)} texts written to {path} in {time.perf_counter() - started:.0f} s\n")
    for reason, n in failed.items():
        print(f"skipped {n}: {reason}")
    summary(lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
