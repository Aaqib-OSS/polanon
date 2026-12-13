"""A judge that labels tokens instead of writing findings: Bielik's hidden states and a linear head.

The generative judge (judge_train.py) writes its findings out token by token. This one reads the
masked text once and gives every token one of :data:`LABELS`; a run of tokens with the same label
is a finding. Nothing is generated, so there is no format to break and no reply to run away.

- The backbone is a GGUF that judge_train.py wrote (the fine-tuned judge, merged), read by
  transformers and trained further with LoRA, the head with it, on judge_data.py's train parts.
  ``--keep N`` keeps only its first N blocks: a tagger needs no next-token prediction, which the
  last blocks serve most.
- A decoder reads left to right, so a token cannot see the words after it. With ``--echo`` (the
  default) the model reads the text twice, a newline between, and the second copy is labelled:
  each of its tokens has seen the whole text once (Springer et al., 2024, "Repetition Improves
  Language Model Embeddings").
- llama.cpp serves the backbone: ``judge_train.py merge`` writes the adapter into the GGUF (with
  ``--drop N:<rest>`` for a cut), ``llama-server --embedding --pooling none --embd-normalize -1``
  returns the hidden state of every token, and the head runs in numpy.

Commands:

- ``check``: the token ids trained on equal llama.cpp's for the same text.
- ``train``: LoRA and the head on the train parts; the adapter and ``head.npz`` of every epoch.
- ``ask``: every text of a part through llama-server and the head; the label probabilities of each
  token are kept in ``runs/<name>.tokens.jsonl``.
- ``decode``: the findings at a threshold, scored as judge_eval.py scores a generative judge, and
  written to ``runs/<name>-t<threshold>.jsonl`` for ``judge_eval.py --score``.
  ``--thresholds 0.3,0.5,0.7`` scores several at once.

Run from the repository root with ``PYTHONPATH=.;benchmarks``; ``train`` in the venv judge_train.py
uses.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import judge_eval as je
import judge_train as jt

#: The labels of a token. A finding's type is its label; O is no finding.
LABELS = ("O", "PERSON", "ORG", "LOCATION", "OTHER")
_EDGE = re.compile(r"^\W+|\W+$")


# ---------- data ----------


def sequence(
    tokenizer: Any, text: str, echo: bool
) -> tuple[str, list[int], list[tuple[int, int, int]]]:
    """The string the server reads, its ids with BOS, and the labelled tokens.

    Each labelled token is (position in the ids, start, end), its bounds in `text`. With `echo`
    only the tokens of the second copy are labelled.
    """
    whole = f"{text}\n{text}" if echo else text
    encoded = tokenizer(whole, add_special_tokens=False, return_offsets_mapping=True)
    ids = [tokenizer.bos_token_id, *encoded["input_ids"]]
    shift = len(text) + 1 if echo else 0
    labelled = []
    for index, (start, end) in enumerate(encoded["offset_mapping"]):
        if end > start and start >= shift:
            labelled.append((index + 1, start - shift, min(end - shift, len(text))))
    return whole, ids, labelled


def token_label(line: dict[str, Any], start: int, end: int) -> int:
    """The label of the letters and digits a token spans, or -100 over a leak too short to score.

    A leak too short to quote is left out of the score, so it teaches nothing either way.
    """
    text = line["masked"]
    chars = [i for i in range(start, end) if text[i].isalnum()] or list(range(start, end))
    votes: Counter[int] = Counter()
    for i in chars:
        label = 0
        for leak in line["leaks"]:
            if leak["start"] <= i < leak["end"]:
                if leak["short"]:
                    return -100
                label = LABELS.index(leak["judge_type"])
        votes[label] += 1
    return votes.most_common(1)[0][0]


def example(tokenizer: Any, line: dict[str, Any], echo: bool) -> tuple[list[int], list[int]]:
    """The ids of one text and the label of each, -100 where nothing is learned."""
    _, ids, labelled = sequence(tokenizer, line["masked"], echo)
    labels = [-100] * len(ids)
    for position, start, end in labelled:
        labels[position] = token_label(line, start, end)
    return ids, labels


def check(args: argparse.Namespace) -> int:
    """Compare the ids of the strings the server reads with llama.cpp's own."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(jt.BASE.parent, gguf_file=jt.BASE.name)
    rng = random.Random(jt.SEED)  # noqa: S311 - a fixed sample, not a secret
    lines = jt.chosen(jt.load(args.data), "train", 1500, rng)
    wrong = 0
    for line in rng.sample(lines, args.sample):
        whole, ids, _ = sequence(tokenizer, line["masked"], args.echo)
        if ids[1:] != jt.llama_tokens(whole, jt.BASE):
            wrong += 1
            print(f"differs: {line['source']}/{line['id']}", file=sys.stderr)
    print(f"{args.sample - wrong} of {args.sample} sampled texts equal llama.cpp's ids")
    return 1 if wrong else 0


# ---------- training ----------


def tensors(data: list[tuple[list[int], list[int]]], group: list[int], pad: int) -> dict[str, Any]:
    """One padded batch: ids, attention mask and token labels."""
    import torch

    width = max(len(data[i][0]) for i in group)
    ids = torch.full((len(group), width), pad, dtype=torch.long)
    mask = torch.zeros((len(group), width), dtype=torch.long)
    labels = torch.full((len(group), width), -100, dtype=torch.long)
    for row, i in enumerate(group):
        seq, marks = data[i]
        ids[row, : len(seq)] = torch.tensor(seq)
        mask[row, : len(seq)] = 1
        labels[row, : len(seq)] = torch.tensor(marks)
    return {"input_ids": ids.cuda(), "attention_mask": mask.cuda(), "labels": labels.cuda()}


def loss_of(backbone: Any, head: Any, batch: dict[str, Any]) -> Any:
    """The cross-entropy of the head's labels over the labelled tokens of a batch."""
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16):
        states = backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
    logits = head(states.float())
    return torch.nn.functional.cross_entropy(
        logits.view(-1, len(LABELS)), batch["labels"].view(-1), ignore_index=-100
    )


def train(args: argparse.Namespace) -> int:
    """LoRA on the backbone and the head with it; both are saved after every epoch."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(jt.BASE.parent, gguf_file=jt.BASE.name)
    pad = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    rng = random.Random(jt.SEED)  # noqa: S311 - a fixed sample, not a secret
    lines = jt.load(args.data)
    picked = jt.chosen(lines, "train", args.kpwr_negatives, rng)
    if args.limit:
        picked = rng.sample(picked, args.limit)
    data = [example(tokenizer, line, args.echo) for line in picked]
    data = [item for item in data if len(item[0]) <= args.max_tokens]
    dev_lines = rng.sample(jt.chosen(lines, "dev", args.kpwr_negatives, rng), args.dev_size)
    dev = [example(tokenizer, line, args.echo) for line in dev_lines]
    dev = [item for item in dev if len(item[0]) <= args.max_tokens]
    marked = Counter(label for _, labels in data for label in labels if label >= 0)
    print(
        f"train {len(data)} texts, labelled tokens {dict(marked)}; dev {len(dev)}", file=sys.stderr
    )

    model = jt.load_model(args.base, "bfloat16")
    blocks = model.config.num_hidden_layers
    if args.keep and args.keep < blocks:
        jt.prune(model, (args.keep, blocks - args.keep))
    backbone = model.model.cuda()
    del model
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()
    config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=list(jt.GGUF_NAMES),
        task_type="FEATURE_EXTRACTION",
    )
    backbone = get_peft_model(backbone, config)
    lora = [p for p in backbone.parameters() if p.requires_grad]
    for parameter in lora:
        parameter.data = parameter.data.float()
    head = torch.nn.Linear(backbone.config.hidden_size, len(LABELS)).cuda()
    optimizer = torch.optim.AdamW(
        [{"params": lora, "lr": args.lr}, {"params": head.parameters(), "lr": args.head_lr}],
        weight_decay=0.0,
    )
    steps = args.epochs * math.ceil(len(jt.batches(data, args.budget, rng)) / args.accumulate)
    warmup = max(1, steps // 30)

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        done = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)

    def dev_loss() -> float:
        backbone.eval()
        total = count = 0.0
        with torch.no_grad():
            for group in jt.batches(dev, args.budget, random.Random(jt.SEED)):  # noqa: S311
                batch = tensors(dev, group, pad)
                tokens = float((batch["labels"] != -100).sum())
                total += float(loss_of(backbone, head, batch)) * tokens
                count += tokens
        backbone.train()
        return total / count

    folder = jt.OUT / args.name
    print(f"dev loss before: {dev_loss():.4f}", file=sys.stderr)
    started, step, seen = time.perf_counter(), 0, 0
    trainable = [*lora, *head.parameters()]
    for epoch in range(1, args.epochs + 1):
        groups = jt.batches(data, args.budget, rng)
        running: list[float] = []
        for index, group in enumerate(groups, 1):
            batch = tensors(data, group, pad)
            loss = loss_of(backbone, head, batch) / args.accumulate
            loss.backward()
            running.append(loss.item() * args.accumulate)
            seen += int(batch["attention_mask"].sum())
            if index % args.accumulate and index != len(groups):
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                spent = time.perf_counter() - started
                print(
                    f"epoch {epoch} step {step}/{steps} loss {sum(running) / len(running):.4f} "
                    f"{seen / spent:.0f} tok/s, {spent / 60:.1f} min, "
                    f"eta {spent / step * (steps - step) / 60:.1f} min",
                    file=sys.stderr,
                )
                running = []
        spent = time.perf_counter() - started
        print(f"epoch {epoch} dev loss {dev_loss():.4f}, {spent / 60:.1f} min", file=sys.stderr)
        out = folder / f"epoch-{epoch}"
        backbone.save_pretrained(out)
        np.savez(
            out / "head.npz",
            weight=head.weight.detach().float().cpu().numpy(),
            bias=head.bias.detach().float().cpu().numpy(),
            labels=np.array(LABELS),
            echo=np.array(args.echo),
            blocks=np.array(backbone.config.num_hidden_layers),
        )
    print(f"saved under {folder}")
    return 0


# ---------- asking the server ----------


def texts_of(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The texts judge_eval.py reads for a part, with the same choice and limit."""
    lines = jt.load(args.data)
    texts = je.chosen(lines, args.part, args.kpwr_negatives)
    if args.limit:
        seen: Counter[str] = Counter()
        kept = []
        for line in texts:
            seen[line["source"]] += 1
            if seen[line["source"]] <= args.limit:
                kept.append(line)
        texts = kept
    return texts


def ask(args: argparse.Namespace) -> int:
    """Label every text with llama-server's per-token states and the head; keep the chances."""
    import httpx
    import numpy as np
    from transformers import AutoTokenizer

    head = np.load(args.head)
    weight, bias, echo = head["weight"], head["bias"], bool(head["echo"])
    tokenizer = AutoTokenizer.from_pretrained(jt.BASE.parent, gguf_file=jt.BASE.name)
    texts = texts_of(args)
    out = je.CACHE / "runs" / f"{args.name}.tokens.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        kept = [json.loads(line) for line in out.open(encoding="utf-8")]
        # A later record of a text overrides an earlier one when the findings are decoded.
        done = {r["key"] for r in kept if not (args.retry_failed and r["error"])}
    todo = [line for line in texts if je._key(line) not in done]
    print(f"{len(texts)} texts, {len(todo)} to ask", file=sys.stderr)
    with httpx.Client(timeout=args.timeout) as client, out.open("a", encoding="utf-8") as file:
        for count, line in enumerate(todo, 1):
            whole, ids, labelled = sequence(tokenizer, line["masked"], echo)
            begun = time.perf_counter()
            error = None
            tokens: list[list[Any]] = []
            try:
                reply = client.post(f"{args.url}/embedding", json={"content": whole})
                reply.raise_for_status()
                states = np.asarray(reply.json()[0]["embedding"], dtype=np.float32)
                if states.shape[0] != len(ids):
                    raise ValueError(f"{states.shape[0]} states for {len(ids)} ids")
                rows = states[[position for position, _, _ in labelled]]
                logits = rows @ weight.T + bias
                logits -= logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                tokens = [
                    [start, end, [round(float(p), 4) for p in row]]
                    for (_, start, end), row in zip(labelled, probs, strict=True)
                ]
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
            seconds = round(time.perf_counter() - begun, 3)
            record = {"key": je._key(line), "seconds": seconds, "tokens": tokens, "error": error}
            file.write(json.dumps(record) + "\n")
            if count % 100 == 0:
                print(f"{count}/{len(todo)}", file=sys.stderr)
    return 0


# ---------- findings ----------


def findings(text: str, tokens: list[list[Any]], threshold: float) -> list[dict[str, str]]:
    """Runs of tokens whose chance of O is below `threshold`, one label each, as findings."""
    runs: list[list[int]] = []
    current: list[int] | None = None
    for start, end, probs in tokens:
        label = 0 if probs[0] >= threshold else 1 + max(range(4), key=lambda i: probs[i + 1])
        if label and current is not None and current[2] == label:
            current[1] = end
            continue
        if current is not None:
            runs.append(current)
        current = [start, end, label] if label else None
    if current is not None:
        runs.append(current)
    out: dict[str, dict[str, str]] = {}
    for start, end, label in runs:
        # A run that ends inside a word takes the whole word, as a quote would.
        while start > 0 and text[start - 1].isalnum():
            start -= 1
        while end < len(text) and text[end].isalnum():
            end += 1
        piece = _EDGE.sub("", text[start:end])
        if len(piece) >= 3 and not je._TOKEN.search(piece):
            out.setdefault(piece, {"text": piece, "type": LABELS[label], "reason": ""})
    return list(out.values())


def decode(args: argparse.Namespace) -> int:
    """Score the findings at each threshold; write the run of the first one for judge_eval.py."""
    texts = texts_of(args)
    source = je.CACHE / "runs" / f"{args.name}.tokens.jsonl"
    asked = {r["key"]: r for r in map(json.loads, source.open(encoding="utf-8"))}
    ledger = {je._key(x) for x in texts if "kpir-ledger" in str(x["id"])}
    print("| Threshold | Named | False alarms / 100 texts | without ledgers | Negatives with one |")
    print("|---:|---:|---:|---:|---:|")
    for threshold in args.thresholds:
        results = {}
        for line in texts:
            record = asked.get(je._key(line))
            if record is None:
                continue
            found = findings(line["masked"], record["tokens"], threshold)
            results[je._key(line)] = {
                "key": record["key"],
                "seconds": record["seconds"],
                "findings": found,
                "raw": None,
                "stop": None,
                "error": record["error"],
            }
        leaks = named = alarms = ledger_alarms = noisy = 0
        for line in texts:
            if je._key(line) not in results:
                continue
            score = je.score_text(line, results[je._key(line)])
            leaks += len(score["leaks"])
            named += sum(score["named"])
            count = score["kinds"]["false alarm"]
            alarms += count
            ledger_alarms += count if je._key(line) in ledger else 0
            noisy += 1 if count and not score["leaks"] else 0
        n = len(results)
        rest = max(1, n - len(ledger & results.keys()))
        print(
            f"| {threshold} | {100 * named / max(1, leaks):.1f}% | "
            f"{100 * alarms / max(1, n):.1f} | "
            f"{100 * (alarms - ledger_alarms) / rest:.1f} | {noisy} |"
        )
        if threshold == args.thresholds[0]:
            out = je.CACHE / "runs" / f"{args.name}-t{threshold}.jsonl"
            with out.open("w", encoding="utf-8") as file:
                for record in results.values():
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 0


def main() -> int:
    """Check tokens, train a head, read texts through a server, or score the findings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "ask", "decode"):
        command = sub.add_parser(name)
        command.add_argument("--data", type=Path, default=jt.CACHE / "judge" / "leaks.jsonl")
    sub.choices["check"].add_argument("--sample", type=int, default=50)
    for name in ("check", "train"):
        sub.choices[name].add_argument(
            "--echo", action=argparse.BooleanOptionalAction, default=True
        )
    learn = sub.choices["train"]
    learn.add_argument("--name", required=True, help="the run's folder under judge/lora")
    learn.add_argument("--base", type=Path, required=True, help="a merged GGUF, judge_train.py's")
    learn.add_argument("--keep", type=int, default=0, help="keep only the first N blocks")
    learn.add_argument("--epochs", type=int, default=2)
    learn.add_argument("--lr", type=float, default=2e-4)
    learn.add_argument("--head-lr", type=float, default=1e-3)
    learn.add_argument("--rank", type=int, default=16)
    learn.add_argument("--budget", type=int, default=16384, help="padded tokens per micro-batch")
    learn.add_argument("--accumulate", type=int, default=2)
    learn.add_argument("--kpwr-negatives", type=int, default=1500)
    learn.add_argument("--max-tokens", type=int, default=3072)
    learn.add_argument("--dev-size", type=int, default=300)
    learn.add_argument("--limit", type=int, default=0, help="train on N texts only (a trial)")
    for name in ("ask", "decode"):
        command = sub.choices[name]
        command.add_argument("--name", required=True, help="the run's name under judge/runs")
        command.add_argument("--part", default="test", choices=("train", "dev", "test", "final"))
        command.add_argument("--kpwr-negatives", type=int, default=400)
        command.add_argument(
            "--limit", type=int, default=0, help="the first N texts of each source"
        )
    sub.choices["ask"].add_argument(
        "--head", type=Path, required=True, help="a head.npz of train's"
    )
    sub.choices["ask"].add_argument("--url", default="http://127.0.0.1:8080")
    sub.choices["ask"].add_argument("--timeout", type=float, default=120.0)
    sub.choices["ask"].add_argument(
        "--retry-failed", action="store_true", help="ask again the texts whose request failed"
    )
    sub.choices["decode"].add_argument(
        "--thresholds",
        type=lambda x: [float(t) for t in x.split(",")],
        default=[0.5],
        help="chances of O below which a token is a finding; the first is written out",
    )
    args = parser.parse_args()
    run = {"check": check, "train": train, "ask": ask, "decode": decode}[args.command]
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
