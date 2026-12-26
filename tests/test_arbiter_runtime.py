"""FastPDN's runtime on the real onnxruntime and tokenizers, with a model of a few bytes.

The other tests of the arbiter stand in for both packages, so a release of either that no longer
has what polanon calls went unnoticed: tokenizers 1.0 lost ``enable_truncation``, and the first
text of a fresh install failed. Here a directory as ``python -m polanon.fastpdn`` writes it is made
on the spot, without torch, the network or FastPDN: a tokenizer of six words, and a network that
looks up each word's label in a table.
"""

import json
import struct

import pytest

pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

from polanon.guards import _fastpdn as fp  # noqa: E402

WORDS = ["[UNK]", "[PAD]", "Jan", "Kowalski", "mieszka", "Gdynia"]
LABELS = ["O", "B-nam_liv_person", "I-nam_liv_person", "B-nam_loc_gpe_city"]
#: The label of each word, in the order of WORDS.
LABEL_OF_WORD = [0, 0, 1, 2, 0, 3]


def _field(number: int, value: int | bytes | str) -> bytes:
    """One field of a protobuf message, the format of an ONNX file; every number here is < 128."""
    if isinstance(value, int):
        return bytes([number << 3, value])
    data = value.encode() if isinstance(value, str) else value
    assert len(data) < 1 << 14
    length = [len(data)] if len(data) < 128 else [len(data) & 127 | 128, len(data) >> 7]
    return bytes([number << 3 | 2, *length]) + data


def _onnx_model() -> bytes:
    """``logits = Gather(table, input_ids)``, with the inputs and the output of the export."""
    float32, int64 = 1, 7

    def tensor_info(name: str, kind: int, axes: list[str]) -> bytes:
        shape = b"".join(_field(1, _field(2, axis)) for axis in axes)
        return _field(1, name) + _field(2, _field(1, _field(1, kind) + _field(2, shape)))

    rows = [[5.0 if i == label else 0.0 for i in range(len(LABELS))] for label in LABEL_OF_WORD]
    values = [value for row in rows for value in row]
    table = (
        _field(1, len(rows))
        + _field(1, len(LABELS))
        + _field(2, float32)
        + _field(8, "table")
        + _field(9, struct.pack(f"<{len(values)}f", *values))
    )
    node = _field(1, "table") + _field(1, "input_ids") + _field(2, "logits") + _field(4, "Gather")
    graph = (
        _field(1, node)
        + _field(2, "labels")
        + _field(5, table)
        + _field(11, tensor_info("input_ids", int64, ["batch", "tokens"]))
        + _field(11, tensor_info("attention_mask", int64, ["batch", "tokens"]))
        + _field(12, tensor_info("logits", float32, ["batch", "tokens", "labels"]))
    )
    return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 17))


@pytest.fixture
def exported(tmp_path):
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / fp.TOKENIZER_FILE))
    (tmp_path / fp.MODEL_FILE).write_bytes(_onnx_model())
    config = {
        "format": fp.FORMAT,
        "labels": LABELS,
        "max_length": 8,
        "stride": 2,
        "unknown_id": 0,
        "pad_id": 1,
        "pad_token": "[PAD]",
        "subword_prefix": None,
    }
    (tmp_path / fp.CONFIG_FILE).write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


def _found(model, text):
    return [(text[e.start : e.end], e.group) for e in model.entities(text)]


def test_an_exported_directory_is_loaded_and_read_by_the_real_packages(exported):
    model = fp.FastPDN(exported, threads=1)
    assert _found(model, "Jan Kowalski mieszka tutaj Gdynia") == [
        ("Jan Kowalski", "nam_liv_person"),
        ("Gdynia", "nam_loc_gpe_city"),
    ]


def test_a_text_longer_than_the_model_reads_is_cut_into_chunks_and_read_to_its_end(exported):
    model = fp.FastPDN(exported)
    text = "Jan Kowalski mieszka Gdynia " * 5
    assert (
        _found(model, text)
        == [
            ("Jan Kowalski", "nam_liv_person"),
            ("Gdynia", "nam_loc_gpe_city"),
        ]
        * 5
    )
