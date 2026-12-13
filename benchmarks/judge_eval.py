"""Measure a stage-2 judge on the leaks polanon leaves in public texts (judge_data.py's dataset).

The judge reads each masked text through polanon's own judge classes, with the prompt of
``polanon/judge/prompt.py`` or a variant from ``judge_prompts.py``, and its findings are scored
against what is still in the clear:

- a leak is **named** when a finding overlaps it, and **covered** when findings cover every letter
  and digit of it. A leak of fewer than three letters or digits is left out: no finding that short
  survives ``judge/parsing.py``;
- a finding over nothing annotated is a **false alarm**, and so is one over what the data says
  must stay readable (pl-pii-bench's public offices). One over another annotated value (a date, an
  age, a country) is counted apart, and so is one over a Polish first name in OpenPII, which does
  not annotate every name its texts hold;
- from the raw reply: findings that quote a token or are no quote of the text, which the parsing
  drops, and replies that are no JSON at all (the judge fails, and polanon falls back).

Every reply is kept in ``~/.cache/polanon/judge/runs/<name>.jsonl``, so a run can be stopped,
resumed and scored again without asking the model twice.

    python benchmarks/judge_eval.py --name bielik-1.5b-q4 --url http://127.0.0.1:8080/v1
    python benchmarks/judge_eval.py --name bielik-1.5b-q4 --score
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from polanon._matching import reading
from polanon.guards.ner import _holds_a_first_name
from polanon.judge import parsing
from polanon.judge.base import Judge, JudgeError
from polanon.policy import CASED_TOKEN_PATTERN

CACHE = Path.home() / ".cache/polanon/judge"
SEED = 2026
_TOKEN = re.compile(CASED_TOKEN_PATTERN)


# ---------- the texts ----------


def chosen(lines: list[dict[str, Any]], part: str, kpwr_negatives: int) -> list[dict[str, Any]]:
    """The texts of one part a judge reads.

    Every OpenPII and pl-pii-bench text, and of KPWr's sentences, most of which name no one in the
    kinds read, every one with a leak and `kpwr_negatives` without, drawn with a fixed seed.
    """
    texts = [line for line in lines if line["part"] == part]
    kpwr = [line for line in texts if line["source"] == "kpwr"]
    with_leak = [line for line in kpwr if _reachable(line)]
    without = [line for line in kpwr if not _reachable(line)]
    random.Random(SEED).shuffle(without)  # noqa: S311 - a fixed sample, not a secret
    picked = {id(line) for line in with_leak + without[:kpwr_negatives]}
    return [line for line in texts if line["source"] != "kpwr" or id(line) in picked]


def _reachable(line: dict[str, Any]) -> list[dict[str, Any]]:
    return [leak for leak in line["leaks"] if not leak["short"]]


# ---------- asking the judge ----------


def make_judge(args: argparse.Namespace, client: httpx.AsyncClient) -> Judge:
    """The polanon judge for the endpoint, with the prompt variant installed."""
    if args.prompt != "polanon":
        import judge_prompts

        judge_prompts.install(args.prompt)
    if args.backend == "ollama":
        from polanon.judge.ollama import OllamaJudge

        return OllamaJudge(args.url, args.model, timeout=args.timeout, client=client)
    from polanon.judge.remote import RemoteJudge

    return RemoteJudge(args.url, "none", args.model, timeout=args.timeout, client=client)


class Reply:
    """Keeps the last HTTP body a client received: the raw reply behind the parsed findings."""

    def __init__(self) -> None:
        """Start empty."""
        self.body: Any = None

    async def __call__(self, response: httpx.Response) -> None:
        """Read and keep the body; httpx calls this for every response."""
        await response.aread()
        try:
            self.body = response.json()
        except ValueError:
            self.body = None

    def content(self) -> tuple[str | None, str | None]:
        """The reply's text and the reason the model stopped, from either API's shape."""
        body = self.body if isinstance(self.body, dict) else {}
        if "choices" in body:
            choice = body["choices"][0] if body["choices"] else {}
            return (choice.get("message") or {}).get("content"), choice.get("finish_reason")
        message = body.get("message") or {}
        return message.get("content"), body.get("done_reason")


async def ask_all(args: argparse.Namespace, texts: list[dict[str, Any]], out: Path) -> None:
    """Ask the judge about every text not yet in `out`, appending one line per text."""
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.open(encoding="utf-8")}
    todo = [line for line in texts if _key(line) not in done]
    print(f"{len(texts)} texts, {len(todo)} to ask", file=sys.stderr)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for line in todo:
        queue.put_nowait(line)
    lock = asyncio.Lock()
    started = time.perf_counter()
    count = 0

    async def worker() -> None:
        nonlocal count
        reply = Reply()
        timeout = httpx.Timeout(args.timeout)
        async with httpx.AsyncClient(timeout=timeout, event_hooks={"response": [reply]}) as client:
            judge = make_judge(args, client)
            while not queue.empty():
                line = queue.get_nowait()
                reply.body = None
                begun = time.perf_counter()
                error = None
                findings = []
                try:
                    found = await judge.review(line["masked"])
                    findings = [
                        {"text": f.text, "type": f.entity_type, "reason": f.reason} for f in found
                    ]
                except JudgeError as exc:
                    error = str(exc)
                seconds = time.perf_counter() - begun
                content, stop = reply.content()
                result = {
                    "key": _key(line),
                    "seconds": round(seconds, 3),
                    "findings": findings,
                    "raw": content,
                    "stop": stop,
                    "error": error,
                }
                async with lock:
                    with out.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    count += 1
                    if count % 50 == 0:
                        rate = (time.perf_counter() - started) / count
                        print(f"{count}/{len(todo)}, {rate:.2f} s a text", file=sys.stderr)

    await asyncio.gather(*(worker() for _ in range(args.concurrency)))


def _key(line: dict[str, Any]) -> str:
    return f"{line['source']}/{line['id']}"


# ---------- scoring ----------


def places(finding: str, masked: str) -> list[tuple[int, int]]:
    """Where a finding stands in the masked text, whitespace read as the parsing reads it."""
    words = reading(finding).split(" ")
    pattern = r"\s+".join(re.escape(word) for word in words if word)
    return [(m.start(), m.end()) for m in re.finditer(pattern, masked)] if pattern else []


def _overlaps(a: tuple[int, int], b: dict[str, Any]) -> bool:
    return a[0] < b["end"] and b["start"] < a[1]


def raw_texts(raw: str | None) -> list[object]:
    """The `text` of every finding in a raw reply, before the parsing drops any."""
    if not isinstance(raw, str):
        return []
    try:
        payload = parsing._decode(raw)
    except JudgeError:
        return []
    items = payload.get("findings") if isinstance(payload, dict) else None
    return [item.get("text") if isinstance(item, dict) else None for item in items or []]


def raw_drops(raw: str | None, masked: str) -> Counter[str]:
    """Why the parsing drops findings of a raw reply: over a token, no quote, too short."""
    drops: Counter[str] = Counter()
    for text in raw_texts(raw):
        if not isinstance(text, str):
            drops["not text"] += 1
            continue
        text = text.strip()
        if _TOKEN.search(text):
            drops["over a token"] += 1
        elif len(text) < parsing.MIN_FINDING_CHARS:
            drops["too short"] += 1
        elif reading(text) not in reading(masked):
            drops["no quote"] += 1
    return drops


def seen_over_a_token(raw: str | None, masked: str, leak: dict[str, Any]) -> bool:
    """Whether a finding dropped for quoting a token stood over the leak: seen, quoted too wide."""
    for text in raw_texts(raw):
        over_token = isinstance(text, str) and _TOKEN.search(text)
        if over_token and any(_overlaps(p, leak) for p in places(text.strip(), masked)):
            return True
    return False


def score_text(line: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """The counts of one text: leaks named and covered, findings by what they fall on."""
    masked = line["masked"]
    leaks = _reachable(line)
    spots = [(f, places(f["text"], masked)) for f in result["findings"]]
    named = [any(_overlaps(p, leak) for _, ps in spots for p in ps) for leak in leaks]
    covered = []
    for leak in leaks:
        inside = {i for _, ps in spots for a, b in ps for i in range(a, b)}
        covered.append(
            all(i in inside for i in range(leak["start"], leak["end"]) if masked[i].isalnum())
        )
    kinds: Counter[str] = Counter()
    for finding, ps in spots:
        if any(_overlaps(p, leak) for p in ps for leak in line["leaks"]):
            kinds["hit"] += 1
        elif any(_overlaps(p, keep) for p in ps for keep in line["keep"]):
            kinds["false alarm"] += 1
        elif any(_overlaps(p, other) for p in ps for other in line["other"]):
            kinds["other annotated"] += 1
        elif line["source"] == "openpii" and _holds_a_first_name(finding["text"]):
            kinds["first name, not annotated"] += 1
        else:
            kinds["false alarm"] += 1
    wide = [
        not hit and seen_over_a_token(result["raw"], masked, leak)
        for leak, hit in zip(leaks, named, strict=True)
    ]
    return {
        "leaks": leaks,
        "named": named,
        "covered": covered,
        "wide": wide,
        "kinds": kinds,
        "drops": raw_drops(result["raw"], masked),
        "error": result["error"],
        "stop": result["stop"],
        "seconds": result["seconds"],
    }


def report(texts: list[dict[str, Any]], results: dict[str, dict[str, Any]]) -> None:
    """Print the measures per source and in all, as markdown."""
    scored = [
        (line, score_text(line, results[_key(line)])) for line in texts if _key(line) in results
    ]
    if not scored:
        print("nothing scored yet")
        return
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for line, s in scored:
        groups.setdefault(line["source"], []).append((line, s))
    groups["all"] = scored
    print(
        "| Source | Texts | Leaks | Named | Covered | Only in a quote over a token | "
        "Texts with a leak flagged | "
        "False alarms / 100 texts | Negatives with a false alarm | Other annotated | "
        "First names, not annotated | Over a token (dropped) | No quote (dropped) | "
        "Failed replies | s / text (median, p95) |"
    )
    print("|---|" + "---:|" * 14)
    for source, items in groups.items():
        leaks = sum(len(s["leaks"]) for _, s in items)
        named = sum(sum(s["named"]) for _, s in items)
        wide = sum(sum(s["wide"]) for _, s in items)
        covered = sum(sum(s["covered"]) for _, s in items)
        with_leak = [s for _, s in items if s["leaks"]]
        flagged = sum(1 for s in with_leak if any(s["named"]))
        negatives = [s for _, s in items if not s["leaks"]]
        noisy = sum(1 for s in negatives if s["kinds"]["false alarm"])
        kinds = sum((s["kinds"] for _, s in items), Counter())
        drops = sum((s["drops"] for _, s in items), Counter())
        failed = sum(1 for _, s in items if s["error"])
        seconds = sorted(s["seconds"] for _, s in items)
        p95 = seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))]
        n = len(items)
        print(
            f"| {source} | {n} | {leaks} | {_share(named, leaks)} | {_share(covered, leaks)} | "
            f"{_share(wide, leaks)} | {_share(flagged, len(with_leak))} | "
            f"{100 * kinds['false alarm'] / n:.1f} | "
            f"{_share(noisy, len(negatives))} | {kinds['other annotated']} | "
            f"{kinds['first name, not annotated']} | {drops['over a token']} | "
            f"{drops['no quote']} | {failed} | "
            f"{statistics.median(seconds):.2f}, {p95:.2f} |"
        )
    print("\nLeaks named, by kind (all sources):\n")
    by_kind: dict[str, list[int]] = {}
    for _, s in scored:
        for leak, hit in zip(s["leaks"], s["named"], strict=True):
            kind = leak["type"] + (f" ({leak['checksum']})" if "checksum" in leak else "")
            kind += "" if leak["whole"] else ", in part"
            counts = by_kind.setdefault(kind, [0, 0])
            counts[0] += hit
            counts[1] += 1
    for kind, (hit, n) in sorted(by_kind.items(), key=lambda item: -item[1][1]):
        print(f"- {kind}: {hit} of {n} ({100 * hit / n:.0f}%)")
    errors = Counter(_SIZE.sub("(N characters)", s["error"]) for _, s in scored if s["error"])
    stops = Counter(s["stop"] for _, s in scored)
    print(f"\nFailed replies: {dict(errors)}\nStop reasons: {dict(stops)}")


#: The length a judge error quotes, folded so the same failure counts once.
_SIZE = re.compile(r"\(\d+ characters\)")


def _share(part: int, whole: int) -> str:
    return f"{part} ({100 * part / whole:.0f}%)" if whole else "-"


def main() -> int:
    """Ask the judge what is missing, then score every reply kept."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="the run's name, its file under runs/")
    parser.add_argument("--data", type=Path, default=CACHE / "leaks.jsonl")
    parser.add_argument("--part", default="test", choices=("train", "dev", "test", "final"))
    parser.add_argument("--source", action="append", help="only these sources (repeatable)")
    parser.add_argument("--kpwr-negatives", type=int, default=400)
    parser.add_argument("--limit", type=int, default=0, help="the first N texts of each source")
    parser.add_argument("--backend", choices=("openai", "ollama"), default="openai")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="bielik")
    parser.add_argument("--prompt", default="polanon", help="polanon, or a judge_prompts.py name")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--score", action="store_true", help="only score the kept replies")
    args = parser.parse_args()

    lines = [json.loads(line) for line in args.data.open(encoding="utf-8")]
    texts = chosen(lines, args.part, args.kpwr_negatives)
    if args.source:
        texts = [line for line in texts if line["source"] in args.source]
    if args.limit:
        seen: Counter[str] = Counter()
        kept = []
        for line in texts:
            seen[line["source"]] += 1
            if seen[line["source"]] <= args.limit:
                kept.append(line)
        texts = kept
    out = CACHE / "runs" / f"{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.score:
        asyncio.run(ask_all(args, texts, out))
    results = {}
    if out.exists():
        results = {json.loads(line)["key"]: json.loads(line) for line in out.open(encoding="utf-8")}
    print(f"\n### {args.name}, {args.part} part, prompt {args.prompt}\n")
    report(texts, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
