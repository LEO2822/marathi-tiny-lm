import json
from pathlib import Path
from runpy import run_path
from unicodedata import normalize

import pytest

from marathi_tiny_lm.akshara import GRAPHEMES, broken_akshara_rate
from marathi_tiny_lm.tok import BYTE_TOKENS, PLACEHOLDER_ESCAPE, Tok, train_tokenizer


@pytest.fixture(scope="module")
def tokenizers(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    clusters = ("क्ष", "ज्ञ", "श्र", "र्‍", "क़", "त्‌")
    inventory = {
        cluster: chr(PLACEHOLDER_ESCAPE + i)
        for i, cluster in enumerate(clusters, start=1)
    }
    documents = ["अभ्यास " * 200, "क्ष ज्ञ श्र र्‍ क़ त्‌", "क ष ज ञ श र त ् ़", "example <eos>"]
    result = {}
    for name, mapping in (
        ("bpe", {}),
        ("akshara", inventory),
        ("akshara_v2", inventory),
    ):
        tokenizer = train_tokenizer(documents, mapping, 299)
        directory = data_dir / "tokenizers" / name
        directory.mkdir(parents=True)
        tokenizer.save(str(directory / "tokenizer.json"))
        (directory / "meta.json").write_text(json.dumps({"inventory": mapping}))
        result[name] = Tok.load(name, data_dir=data_dir)
        assert all(tokenizer.token_to_id(label) is not None for label in BYTE_TOKENS)
        assert all(
            tokenizer.token_to_id(symbol) is not None for symbol in mapping.values()
        )
    return result, inventory


@pytest.mark.parametrize("name", ["bpe", "akshara", "akshara_v2"])
def test_losslessness(name, tokenizers):
    tokens, _ = tokenizers
    tok = tokens[name]
    texts = [
        "क्षज्ञश्र र्‍ क़ त्‌\n\n१२३ English 42! 🧑🏽‍💻 𠀀",
        "\r\n\n\t  \x00a\xa0b ▁ <eos><0xA0> >",
        "e\u0301 café",
        "\U000f0000\U000f0001ि\U000f0006क्ष\U00100000",
        "",
    ]
    for text, ids in zip(texts, tok.encode_batch(texts), strict=True):
        span_ids, spans = tok.encode_with_spans(text)
        assert ids == tok.encode(text) == span_ids
        assert tok.eos_id not in ids
        assert len(spans) == len(ids)
        assert all(0 <= start < end <= len(text) for start, end in spans)
        assert tok.decode([*ids, tok.eos_id]) == normalize("NFC", text)


def test_inventory_aksharas_stay_atomic(tokenizers):
    tokens, inventory = tokenizers
    text = "Aक्षज्ञ Bश्र र्‍ क़त्‌ 🧑🏽‍💻"
    _, spans = tokens["akshara"].encode_with_spans(text)
    boundaries = {point for span in spans for point in span}
    seen = set()
    for cluster in GRAPHEMES.finditer(text):
        if cluster[0] in inventory:
            seen.add(cluster[0])
            assert not boundaries.intersection(
                range(cluster.start() + 1, cluster.end())
            )
    assert seen == inventory.keys()

    text = text.removesuffix(" 🧑🏽‍💻")
    _, spans = tokens["bpe"].encode_with_spans(text)
    assert broken_akshara_rate(text, spans)["broken"] > 0


def test_filtered_inventory_keeps_only_devanagari_bases():
    script = Path(__file__).resolve().parents[1] / "scripts" / "03_train_tokenizers.py"
    build_inventory = run_path(str(script))["build_inventory"]
    documents = [" ि"] * 3 + ["का", "का", "आः", "१ः", "x\u0301", "কি", "क"]

    legacy, _ = build_inventory(documents)
    assert next(iter(legacy), None) == " ि"

    filtered, coverage = build_inventory(documents, cap=10, devanagari_only=True)
    assert list(filtered) == ["का", "आः"]
    assert coverage["inventory_coverage"] == pytest.approx(3 / 9)

    capped, coverage = build_inventory(documents, cap=1, devanagari_only=True)
    assert list(capped) == ["का"]
    assert coverage["inventory_cap"] == 1
