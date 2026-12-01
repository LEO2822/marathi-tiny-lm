"""Test-set evaluation per DESIGN.md rules 1 and 5. Writes results/eval_<tok>.json.

1. Losslessness: decode(encode(doc)) == doc for every test document, no EOS inside a document,
   all ids < vocab. The token stream (doc ids + EOS after each doc) must equal test.bin.
2. BPC: sliding windows (ctx, stride ctx/2) over [EOS] + stream, so the first token has an EOS as
   context and every stream token (EOS included) is scored exactly once. Bits / document codepoints.
3. Tokens per char and the tokenizer broken-akshara rate on the test text.
4. Per-token bits, aligned with the stream (doc ids + EOS per doc), go to
   results/token_bits_<tok>[_<test>].npz (arrays `bits` float32 and `ids` uint16) for 10_buckets.py.

  uv run scripts/06_eval.py                 # both tokenizers
  uv run scripts/06_eval.py --tok bpe
  uv run scripts/06_eval.py --test test_clean   # after 08_decontam.py
"""

import argparse
import json
import math
from pathlib import Path
from unicodedata import normalize

import mlx.core as mx
import numpy as np
from mlx import nn

from marathi_tiny_lm.akshara import broken_akshara_rate
from marathi_tiny_lm.model import load_trained
from marathi_tiny_lm.tok import Tok, iter_documents

ROOT = Path(__file__).resolve().parents[1]


def windows(n: int, ctx: int, stride: int):
    """Plan over s = [EOS] + stream (len n + 1): yield (w, e, k) meaning inputs s[w:e],
    targets s[w+1:e+1], score the last k targets. Each target is scored once; after the first
    window every scored target has at least ctx - stride + 1 tokens of context."""
    done, w = 0, 0
    while done < n:
        e = min(w + ctx, n)
        yield w, e, e - done
        done, w = e, w + stride


def check_windows() -> None:
    for n in range(1, 60):
        hits = np.zeros(n + 1, int)
        for i, (w, e, k) in enumerate(windows(n, 8, 4)):
            hits[e - k + 1 : e + 1] += 1  # absolute target positions in s
            assert i == 0 or (e - k + 1) - w >= 8 - 4 + 1
        assert hits[0] == 0 and (hits[1:] == 1).all(), n


def test_bits(
    model: nn.Module, s: np.ndarray, ctx: int, batch: int = 32
) -> tuple[float, np.ndarray]:
    """Return (total bits, bits per target of s[1:])."""
    plan = list(windows(len(s) - 1, ctx, ctx // 2))
    total = 0.0
    per_token = np.full(len(s) - 1, np.nan, np.float32)
    for i in range(0, len(plan), batch):
        chunk = plan[i : i + batch]
        groups = (
            [chunk] if all(e - w == ctx for w, e, _ in chunk) else [[p] for p in chunk]
        )
        for g in groups:  # full windows batched, a short last window alone
            x = mx.array(np.stack([s[w:e] for w, e, _ in g]))
            y = mx.array(np.stack([s[w + 1 : e + 1] for w, e, _ in g]))
            nll = nn.losses.cross_entropy(
                model(x).astype(mx.float32), y, reduction="none"
            )
            nll = np.array(nll).astype(np.float64)
            total += sum(
                row[len(row) - k :].sum() for row, (_, _, k) in zip(nll, g, strict=True)
            )
            for row, (_, e, k) in zip(nll, g, strict=True):
                assert np.isnan(per_token[e - k : e]).all()  # each target scored once
                per_token[e - k : e] = row[len(row) - k :] / math.log(2)
    assert not np.isnan(per_token).any()
    return total / math.log(2), per_token


def evaluate(
    name: str, runs_root: Path, data_dir: Path, test: str
) -> tuple[dict, np.ndarray, np.ndarray]:
    model, run_cfg, step = load_trained(runs_root / name)
    vocab, ctx = run_cfg["model"]["vocab_size"], run_cfg["model"]["ctx_len"]
    tok = Tok.load(name, data_dir=data_dir)
    assert tok.vocab_size <= vocab, (tok.vocab_size, vocab)

    docs = list(iter_documents(data_dir / "clean" / f"{test}.txt"))
    stream, broken, multi = [], 0, 0
    for doc in docs:
        assert doc == normalize("NFC", doc)
        ids = tok.encode(doc)
        assert tok.decode(ids) == doc, f"{name}: not lossless on a test doc"
        assert tok.eos_id not in ids and max(ids) < vocab
        span_ids, spans = tok.encode_with_spans(doc)
        assert span_ids == ids
        r = broken_akshara_rate(doc, spans)
        broken, multi = broken + r["broken"], multi + r["total"]
        stream += ids + [tok.eos_id]
    stream = np.array(stream, dtype=np.uint16)
    test_bin = data_dir / "tokens" / name / "test.bin"
    if test == "test" and test_bin.exists():
        on_disk = np.fromfile(test_bin, dtype=np.uint16)
        assert np.array_equal(on_disk, stream), f"{name}: stream != {test_bin}"
    print(
        f"{name}: lossless on {len(docs)} docs, {len(stream):,} tokens; scoring...",
        flush=True,
    )

    s = np.concatenate([[tok.eos_id], stream]).astype(np.int32)
    bits, per_token = test_bits(model, s, ctx)
    chars = sum(len(d) for d in docs)
    res = {
        "tokenizer": name,
        "test_set": test,
        "checkpoint_step": step,
        "train_steps": run_cfg["steps"],
        "final": step == run_cfg["steps"],
        "ctx_len": ctx,
        "stride": ctx // 2,
        "test_docs": len(docs),
        "test_chars": chars,
        "test_tokens": len(stream),
        "tokens_per_char": len(stream) / chars,
        "bits": bits,
        "bpc": bits / chars,
        "nats_per_token": bits * math.log(2) / len(stream),
        "broken_akshara": {
            "broken": broken,
            "total": multi,
            "rate": broken / multi if multi else 0.0,
        },
    }
    return res, per_token, stream


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", nargs="+", default=["bpe", "akshara"])
    ap.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument(
        "--test", default="test", help="data/clean/<test>.txt, e.g. test_clean"
    )
    args = ap.parse_args()
    check_windows()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.test == "test" else f"_{args.test}"
    for name in args.tok:
        res, per_token, stream = evaluate(
            name, args.runs_root, args.data_dir, args.test
        )
        res["token_bits_file"] = f"token_bits_{name}{suffix}.npz"
        np.savez_compressed(
            args.results_dir / res["token_bits_file"], bits=per_token, ids=stream
        )
        if not res["final"]:
            print(
                f"warning: {name} checkpoint is at step {res['checkpoint_step']}/{res['train_steps']}"
            )
        (args.results_dir / f"eval_{name}{suffix}.json").write_text(
            json.dumps(res, indent=1)
        )
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
