"""Fine-tune Bielik into polanon's stage-2 judge: LoRA on the train parts of the leak data.

The model learns to answer polanon's own judge prompt (``polanon.judge.prompt``) with the leaks
``judge_data.py`` recorded, so the result drops into ``OllamaJudge`` or ``RemoteJudge`` unchanged.

Commands:

- ``check``: the token ids this script trains on equal llama.cpp's for the same text; a model
  trained on other ids would never see its own prompt again.
- ``train``: LoRA on the train parts, the dev loss after each epoch, the adapter of each epoch.
- ``merge``: the base GGUF written again with the LoRA delta added to its weights. Its metadata
  and tokenizer are copied as they are. Quantize the result with ``llama-quantize``, serve it with
  ``llama-server --no-jinja`` and measure it with ``judge_eval.py``.
- ``calibration``: train sequences as text, for ``llama-imatrix --parse-special``, so that a low-bit
  quantization keeps precise what this task uses.
- ``distances``: for a run of blocks, how little it changes the hidden state on train sequences,
  to choose which to cut (Gromov et al., "The Unreasonable Ineffectiveness of the Deeper Layers",
  2024). ``train --base <merged> --drop START:COUNT`` then heals the cut model with LoRA, and
  ``merge --base <merged> --drop START:COUNT`` writes it with the blocks renumbered.

Tokens: the official GGUF sets ``add_space_prefix``, so llama.cpp puts a space before the text
after every special token ("<|im_start|>" then "▁system"). That is how Bielik was trained: on chat
text its loss is far lower with the space than without (407 against 660 nats over four short
chats). The tokenizer transformers builds from the GGUF leaves the space out, so :func:`encode`
tokenizes the text between special tokens fragment by fragment instead.

Serving: with ``--jinja`` llama-server (b13171) tokenizes the chat input again, finds that the
pieces do not match the text because of that space, and fails every request under a JSON grammar,
which ``RemoteJudge`` asks for ("Unexpected empty grammar stack after accepting piece"). With
``--no-jinja`` it applies its built-in ChatML template, which gives the same ids.

The base is the official fp16 GGUF of Bielik-1.5B-v3.0-Instruct (Apache-2.0, not gated), read by
transformers with ``gguf_file``. Its blocks carry a bias on every linear layer, which a stock
``LlamaConfig`` drops: it is loaded with ``attention_bias`` and ``mlp_bias`` on, or the model
trained is not the one llama.cpp serves.

Run from the repository root with ``PYTHONPATH=.;benchmarks``, in a venv that has transformers,
peft and gguf (``--system-site-packages`` brings torch and spaCy).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from polanon.judge.prompt import JUDGE_SYSTEM_PROMPT, build_user_prompt

# transformers otherwise fetches "kernels" from the Hugging Face Hub and runs their code.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

CACHE = Path.home() / ".cache" / "polanon"
BASE = CACHE / "models" / "bielik-1.5b-v3.0-instruct-gguf" / "Bielik-1.5B-v3.0-Instruct-fp16.gguf"
LLAMA_CPP = CACHE / "llama.cpp" / "b13171-vulkan"
OUT = CACHE / "judge" / "lora"
SEED = 2026

#: The reason a finding gives, by the kind of value that leaked. Short: the model writes it out for
#: every finding.
REASONS = {
    "PERSON": "imię lub nazwisko",
    "LOCATION": "nazwa miejscowości",
    "ADDRESS": "adres",
    "POSTAL_CODE": "kod pocztowy",
    "ORG": "nazwa firmy",
    "PHONE": "numer telefonu",
    "EMAIL": "adres e-mail",
    "PESEL": "numer PESEL",
    "NIP": "numer NIP",
    "REGON": "numer REGON",
    "PL_ID": "numer dowodu osobistego",
    "PASSPORT": "numer paszportu",
    "DRIVING_LICENCE": "numer prawa jazdy",
    "CREDIT_CARD": "numer karty",
    "IBAN": "numer konta",
    "PLATE": "numer rejestracyjny",
    "VIN": "numer VIN",
    "BIRTH_DATE": "data urodzenia",
}
#: The reason of a kind REASONS does not name.
OTHER_REASON = "dane identyfikujące"

#: The LoRA targets, every linear layer of a block, and their names in a GGUF.
GGUF_NAMES = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}


# ---------- data ----------


def load(path: Path) -> list[dict[str, Any]]:
    """The records of ``judge_data.py``."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def reachable(line: dict[str, Any]) -> list[dict[str, Any]]:
    """The leaks a judge can name: long enough to pass the parsing."""
    return [leak for leak in line["leaks"] if not leak["short"]]


def chosen(
    lines: list[dict[str, Any]], part: str, kpwr_negatives: int, rng: random.Random
) -> list[dict[str, Any]]:
    """The texts of a part to learn from.

    Every text with a reachable leak and every text without a leak; of KPWr's many sentences with
    no leak, only `kpwr_negatives`. A text whose only leaks are too short is left out: its answer
    is neither empty nor anything the parsing would keep.
    """
    usable = [x for x in lines if x["part"] == part and (reachable(x) or not x["leaks"])]
    kept = [x for x in usable if x["source"] != "kpwr" or x["leaks"]]
    negatives = [x for x in usable if x["source"] == "kpwr" and not x["leaks"]]
    rng.shuffle(negatives)
    return kept + negatives[:kpwr_negatives]


def target(line: dict[str, Any]) -> str:
    """The reply the judge should give for one text: every reachable leak once, in text order."""
    findings: list[dict[str, str]] = []
    seen: set[str] = set()
    for leak in sorted(reachable(line), key=lambda leak: leak["start"]):
        if leak["text"] in seen:
            continue
        seen.add(leak["text"])
        reason = REASONS.get(leak["type"], OTHER_REASON)
        findings.append({"text": leak["text"], "type": leak["judge_type"], "reason": reason})
    return json.dumps({"findings": findings}, ensure_ascii=False)


# ---------- tokens ----------

#: The special tokens of Bielik's ChatML template. The text between two is a fragment of its own.
_SPECIAL = re.compile(r"(<s>|</s>|<\|im_start\|>|<\|im_end\|>)")


def encode(tokenizer: Any, text: str) -> list[int]:
    """The ids llama.cpp reads `text` as: special tokens parsed, each fragment tokenized alone."""
    ids: list[int] = []
    for piece in _SPECIAL.split(text):
        if not piece:
            continue
        if _SPECIAL.fullmatch(piece):
            ids.append(tokenizer.convert_tokens_to_ids(piece))
        else:
            ids.extend(tokenizer(piece, add_special_tokens=False)["input_ids"])
    return ids


def prompt_text(tokenizer: Any, masked: str) -> str:
    """The prompt the judges send for `masked`, rendered by the model's own chat template."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(masked)},
    ]
    return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def sequence(tokenizer: Any, line: dict[str, Any]) -> tuple[list[int], int] | None:
    """The ids of prompt and reply and where the reply starts, or None when they do not split.

    The prompt's ids must be a prefix of the whole's, or the model would learn to continue a
    prompt the server never sends.
    """
    prompt = prompt_text(tokenizer, line["masked"])
    ids = encode(tokenizer, prompt + target(line) + "<|im_end|>")
    head = encode(tokenizer, prompt)
    return (ids, len(head)) if ids[: len(head)] == head else None


def build(
    tokenizer: Any, lines: list[dict[str, Any]], max_tokens: int
) -> tuple[list[tuple[list[int], int]], int, int]:
    """The sequences of `lines`, with how many were too long and how many did not split."""
    out: list[tuple[list[int], int]] = []
    long = unsplit = 0
    for line in lines:
        made = sequence(tokenizer, line)
        if made is None:
            unsplit += 1
        elif len(made[0]) > max_tokens:
            long += 1
        else:
            out.append(made)
    return out, long, unsplit


def llama_tokens(text: str, model: Path) -> list[int]:
    """The ids llama.cpp gives `text` with `model`'s vocabulary: special tokens parsed, no BOS."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "text.txt"
        path.write_text(text, encoding="utf-8", newline="")  # no CRLF on Windows
        command = [str(LLAMA_CPP / "llama-tokenize.exe"), "-m", str(model), "-f", str(path)]
        # The server reads a message as it is; the tool would read "\\n" in it as a newline.
        command += ["--ids", "--log-disable", "--no-bos", "--no-escape"]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True)  # noqa: S603
    return list(json.loads([x for x in done.stdout.splitlines() if x.startswith("[")][-1]))


def check(args: argparse.Namespace) -> int:
    """Compare this script's ids with llama.cpp's, and count the sequences that do not split."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE.parent, gguf_file=BASE.name)
    rng = random.Random(SEED)  # noqa: S311 - a fixed sample, not a secret
    lines = chosen(load(args.data), "train", args.kpwr_negatives, rng)
    wrong = 0
    for line in rng.sample(lines, args.sample):
        text = prompt_text(tokenizer, line["masked"]) + target(line) + "<|im_end|>"
        if encode(tokenizer, text) != llama_tokens(text, args.gguf):
            wrong += 1
            print(f"differs: {line['source']}/{line['id']}", file=sys.stderr)
    print(
        f"{args.sample - wrong} of {args.sample} sampled sequences equal llama.cpp's ids "
        f"on {args.gguf.name}"
    )
    built, long, unsplit = build(tokenizer, lines, args.max_tokens)
    print(f"train: {len(built)} sequences, {long} too long, {unsplit} that do not split")
    return 1 if wrong or unsplit else 0


# ---------- training ----------


def batches(data: list[tuple[list[int], int]], budget: int, rng: random.Random) -> list[list[int]]:
    """Indices of `data` grouped by length, each group at most `budget` padded tokens, shuffled."""
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups: list[list[int]] = []
    current: list[int] = []
    for i in order:
        width = len(data[i][0])
        if current and width * (len(current) + 1) > budget:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    rng.shuffle(groups)
    return groups


def tensors(data: list[tuple[list[int], int]], group: list[int], pad: int) -> dict[str, Any]:
    """One padded batch: ids, attention mask, and labels that score the reply only."""
    import torch

    width = max(len(data[i][0]) for i in group)
    ids = torch.full((len(group), width), pad, dtype=torch.long)
    mask = torch.zeros((len(group), width), dtype=torch.long)
    labels = torch.full((len(group), width), -100, dtype=torch.long)
    for row, i in enumerate(group):
        seq, start = data[i]
        ids[row, : len(seq)] = torch.tensor(seq)
        mask[row, : len(seq)] = 1
        labels[row, start : len(seq)] = torch.tensor(seq[start:])
    return {"input_ids": ids.cuda(), "attention_mask": mask.cuda(), "labels": labels.cuda()}


def dev_loss(model: Any, data: list[tuple[list[int], int]], budget: int, pad: int) -> float:
    """The mean loss over the reply tokens of the dev sequences."""
    import torch

    model.eval()
    total = count = 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for group in batches(data, budget, random.Random(SEED)):  # noqa: S311 - a fixed order
            batch = tensors(data, group, pad)
            tokens = float((batch["labels"][:, 1:] != -100).sum())
            total += float(model(**batch).loss) * tokens
            count += tokens
    model.train()
    return total / count


def load_model(path: Path, dtype: str) -> Any:
    """A GGUF as a transformers model on the CPU, its biases kept, its weights plain tensors."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path.parent,
        gguf_file=path.name,
        dtype=torch.float32,
        attention_bias=True,
        mlp_bias=True,
    )
    # Read in float32 the GGUF becomes plain Linear layers; cast after, they run on tensor cores.
    # Asked for bfloat16 directly, transformers keeps the GGUF weights packed and slower.
    return model.to(getattr(torch, dtype))


def prune(model: Any, drop: tuple[int, int]) -> None:
    """Remove `count` blocks from block `start` on, and number the rest again."""
    import torch

    start, count = drop
    kept = [*model.model.layers[:start], *model.model.layers[start + count :]]
    model.model.layers = torch.nn.ModuleList(kept)
    model.config.num_hidden_layers = len(kept)
    kinds = getattr(model.config, "layer_types", None)
    if kinds:
        model.config.layer_types = [*kinds[:start], *kinds[start + count :]]
    for index, layer in enumerate(kept):
        layer.self_attn.layer_idx = index


def train(args: argparse.Namespace) -> int:
    """LoRA on the train parts; the adapter of every epoch is saved under ``OUT/<name>``."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE.parent, gguf_file=BASE.name)
    pad = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    rng = random.Random(SEED)  # noqa: S311 - a fixed sample, not a secret
    lines = load(args.data)
    picked = chosen(lines, "train", args.kpwr_negatives, rng)
    if args.limit:
        picked = rng.sample(picked, args.limit)
    data, long, unsplit = build(tokenizer, picked, args.max_tokens)
    dev_lines = chosen(lines, "dev", args.kpwr_negatives, rng)
    dev, _, _ = build(tokenizer, rng.sample(dev_lines, args.dev_size), args.max_tokens)
    with_leak = sum(1 for line in picked if reachable(line))
    print(
        f"train {len(data)} sequences ({with_leak} with a finding), {long} too long, "
        f"{unsplit} unsplit; dev {len(dev)}",
        file=sys.stderr,
    )

    model = load_model(args.base, args.dtype)
    if args.drop:
        prune(model, args.drop)
    model = model.cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=list(GGUF_NAMES),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for parameter in trainable:
        parameter.data = parameter.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(batches(data, args.budget, rng)) / args.accumulate)
    warmup = max(1, steps // 30)

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        done = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"dev loss before: {dev_loss(model, dev, args.budget, pad):.4f}", file=sys.stderr)
    model.train()
    started, step, seen = time.perf_counter(), 0, 0
    for epoch in range(1, args.epochs + 1):
        groups = batches(data, args.budget, rng)
        running: list[float] = []
        for index, group in enumerate(groups, 1):
            batch = tensors(data, group, pad)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / args.accumulate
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
        loss_now = dev_loss(model, dev, args.budget, pad)
        print(
            f"epoch {epoch} dev loss {loss_now:.4f}, "
            f"{seen / spent:.0f} tok/s, {spent / 60:.1f} min",
            file=sys.stderr,
        )
        model.save_pretrained(folder / f"epoch-{epoch}")
    print(f"saved under {folder}")
    return 0


# ---------- for the server: calibration and cuts ----------


def calibration(args: argparse.Namespace) -> int:
    """Write train sequences as text, one after another, for ``llama-imatrix --parse-special``."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE.parent, gguf_file=BASE.name)
    rng = random.Random(SEED)  # noqa: S311 - a fixed sample, not a secret
    lines = chosen(load(args.data), "train", args.kpwr_negatives, rng)
    with Path(args.out).open("w", encoding="utf-8", newline="") as file:
        for line in rng.sample(lines, args.count):
            file.write(prompt_text(tokenizer, line["masked"]) + target(line) + "<|im_end|>\n")
    print(f"wrote {args.count} train sequences to {args.out}")
    return 0


def distances(args: argparse.Namespace) -> int:
    """For each size, the run of blocks whose removal changes the hidden state least.

    For a run of `n` blocks from block `l`: the mean angular distance, over every token of train
    sequences, between the state entering block `l` and the state entering block `l + n`. The
    smaller it is, the less the run does. The last block is always kept.
    """
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE.parent, gguf_file=BASE.name)
    rng = random.Random(SEED)  # noqa: S311 - a fixed sample, not a secret
    lines = chosen(load(args.data), "train", args.kpwr_negatives, rng)
    data, _, _ = build(tokenizer, rng.sample(lines, args.count), args.max_tokens)
    model = load_model(args.base, "bfloat16").cuda().eval()
    blocks = model.config.num_hidden_layers
    sums = torch.zeros(blocks, blocks, dtype=torch.float64)  # [start, size]
    tokens = 0
    with torch.no_grad():
        for seq, _ in data:
            out = model(torch.tensor([seq]).cuda(), output_hidden_states=True)
            # hidden_states[l] enters block l; the last one is after the final norm.
            states = torch.stack(out.hidden_states[:blocks])[:, 0].float()
            states = torch.nn.functional.normalize(states, dim=-1)
            for size in range(1, blocks):
                cos = (states[: blocks - size] * states[size:]).sum(-1).clamp(-1.0, 1.0)
                sums[: blocks - size, size] += (torch.arccos(cos) / math.pi).sum(-1).double().cpu()
            tokens += len(seq)
    print("| Blocks cut | From | To | Distance | Next best start |")
    print("|---:|---:|---:|---:|---:|")
    for size in args.sizes:
        row = sums[: blocks - size, size] / tokens
        order = row.argsort().tolist()
        start = order[0]
        print(f"| {size} | {start} | {start + size - 1} | {float(row[start]):.4f} | {order[1]} |")
    return 0


def _drop(text: str) -> tuple[int, int]:
    """``START:COUNT`` as two numbers."""
    start, count = text.split(":")
    return int(start), int(count)


# ---------- merge ----------


def _permute(weight: Any, heads: int) -> Any:
    """Order the rows of a query or key matrix as llama.cpp's converter does for RoPE."""
    rows = weight.shape[0]
    shaped = weight.reshape(heads, 2, rows // heads // 2, *weight.shape[1:])
    return shaped.swapaxes(1, 2).reshape(weight.shape)


def _field(reader: Any, name: str) -> Any:
    return reader.fields[name].contents()


def merge(args: argparse.Namespace) -> int:
    """Write the base GGUF again: blocks cut if asked, the adapter's delta added if one is given.

    An adapter trained with ``--drop`` numbers the blocks after the cut, as this writes them.
    """
    import gguf
    import numpy as np
    from safetensors.numpy import load_file

    weights: dict[str, Any] = {}
    scale = 0.0
    if args.adapter:
        adapter = Path(args.adapter)
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        scale = config["lora_alpha"] / config["r"]
        weights = load_file(adapter / "adapter_model.safetensors")
    reader = gguf.GGUFReader(args.base)
    arch = str(_field(reader, gguf.Keys.General.ARCHITECTURE))
    kept = list(range(int(_field(reader, f"{arch}.block_count"))))
    if args.drop:
        start, count = args.drop
        kept = [*kept[:start], *kept[start + count :]]
    number = {old: new for new, old in enumerate(kept)}
    heads = int(_field(reader, f"{arch}.attention.head_count"))
    kv_heads = int(_field(reader, f"{arch}.attention.head_count_kv"))
    pattern = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_A\.weight$")
    deltas: dict[str, Any] = {}
    for key, a in weights.items():
        found = pattern.search(key)
        if not found:
            continue
        b = weights[key.replace("lora_A", "lora_B")]
        delta = (b.astype(np.float32) @ a.astype(np.float32)) * scale
        layer, module = found.groups()
        if module == "q_proj":
            delta = _permute(delta, heads)
        elif module == "k_proj":
            delta = _permute(delta, kv_heads)
        deltas[f"blk.{layer}.{GGUF_NAMES[module]}.weight"] = delta

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(args.out, arch=arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        value = len(kept) if field.name == f"{arch}.block_count" else field.contents()
        writer.add_key_value(field.name, value, kind, sub_type=sub)
    block = re.compile(r"blk\.(\d+)\.(.+)")
    data = []
    for tensor in reader.tensors:
        name = tensor.name
        found = block.fullmatch(name)
        if found:
            if int(found.group(1)) not in number:
                continue
            name = f"blk.{number[int(found.group(1))]}.{found.group(2)}"
        values = tensor.data
        if name in deltas:
            values = (values.astype(np.float32) + deltas.pop(name)).astype(values.dtype)
        data.append(values)
        writer.add_tensor_info(name, values.shape, values.dtype, values.nbytes, tensor.tensor_type)
    if deltas:
        raise SystemExit(f"no base tensor for {sorted(deltas)[:3]}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for values in data:
        writer.write_tensor_data(values, tensor_endianess=reader.endianess)
    writer.close()
    print(f"wrote {args.out}")
    return 0


def main() -> int:
    """Check the tokens, train an adapter, merge one into a GGUF, or prepare a cut."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "calibration", "distances"):
        command = sub.add_parser(name)
        command.add_argument("--data", type=Path, default=CACHE / "judge" / "leaks.jsonl")
        command.add_argument("--kpwr-negatives", type=int, default=1500)
        command.add_argument("--max-tokens", type=int, default=1536)
    for name in ("train", "distances"):
        sub.choices[name].add_argument(
            "--base", type=Path, default=BASE, help="the GGUF to start from"
        )
    sub.choices["calibration"].add_argument("--out", required=True, help="the text file to write")
    sub.choices["calibration"].add_argument("--count", type=int, default=400)
    sub.choices["distances"].add_argument("--count", type=int, default=200)
    sizes = sub.choices["distances"]
    sizes.add_argument(
        "--sizes", type=lambda x: [int(n) for n in x.split(",")], default=[4, 8, 12, 16]
    )
    sub.choices["check"].add_argument("--sample", type=int, default=30)
    sub.choices["check"].add_argument("--gguf", type=Path, default=BASE, help="whose vocabulary")
    learn = sub.choices["train"]
    learn.add_argument("--name", required=True, help="the run's folder under OUT")
    learn.add_argument("--epochs", type=int, default=2)
    learn.add_argument("--lr", type=float, default=2e-4)
    learn.add_argument("--rank", type=int, default=16)
    learn.add_argument("--budget", type=int, default=12288, help="padded tokens per micro-batch")
    learn.add_argument("--accumulate", type=int, default=2)
    learn.add_argument("--dev-size", type=int, default=300)
    learn.add_argument("--limit", type=int, default=0, help="train on N texts only (a trial)")
    learn.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    learn.add_argument("--drop", type=_drop, help="START:COUNT, blocks to cut before training")
    join = sub.add_parser("merge")
    join.add_argument("--base", type=Path, default=BASE, help="the GGUF to write again")
    join.add_argument("--adapter", help="a folder ``train`` saved")
    join.add_argument("--drop", type=_drop, help="START:COUNT, blocks to cut, as in training")
    join.add_argument("--out", required=True, help="the fp16 GGUF to write")
    args = parser.parse_args()
    commands = {"check": check, "train": train, "merge": merge}
    run = {**commands, "calibration": calibration, "distances": distances}[args.command]
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
