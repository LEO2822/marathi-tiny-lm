"""Paired per-word bits per character in fixed word buckets. Needs 06_eval.py outputs.

Every token's bits go to the word holding the token's last character (words are maximal runs of
non-whitespace, so a leading space goes with the next word). Whitespace-only tokens and EOS go to
"other". Words are the same for every tokenizer, so per-word bits are paired across arms.

Buckets (fixed before looking at results):
  all words; words with a virama conjunct (U+094D + consonant); words in which `bpe` cuts a
  multi-codepoint akshara; words with a multi-codepoint akshara outside the `akshara` inventory;
  word frequency in the first --train-chars of train.txt (unseen, 1-9, 10-99, 100-999, 1000+).
Bucket BPC = bucket bits / codepoints of the bucket's words (spaces not counted), so it is not the
headline BPC. "total" = all words + other and equals the headline. CIs: 95% paired bootstrap over
documents, one resample matrix shared by all arms and buckets.

  uv run scripts/10_buckets.py --test test_clean
  uv run scripts/10_buckets.py --tok bpe akshara akshara_v2 --test test_clean
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from marathi_tiny_lm.analysis import WORD, boot_weights, ci95, doc_words, word_bits
from marathi_tiny_lm.tok import Tok, iter_documents

ROOT = Path(__file__).resolve().parents[1]
FREQ = [
    (0, 1, "unseen"),
    (1, 10, "1-9"),
    (10, 100, "10-99"),
    (100, 1000, "100-999"),
    (1000, np.inf, "1000+"),
]
BUCKETS = [
    "all words",
    "virama conjunct",
    "bpe cuts an akshara",
    "rare akshara",
    *(f"train freq {label}" for *_, label in FREQ),
    "other (whitespace, EOS)",
    "total",
]


def train_counts(path: Path, n_chars: int) -> Counter:
    """Word counts over the first lines of `path` that reach n_chars characters."""
    counts, seen = Counter(), 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            counts.update(WORD.findall(line))
            seen += len(line)
            if seen >= n_chars:
                break
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", nargs="+", default=["bpe", "akshara"])
    ap.add_argument("--test", default="test")
    ap.add_argument("--train-chars", type=int, default=100_000_000)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    assert "bpe" in args.tok, "differences are reported against bpe"
    suffix = "" if args.test == "test" else f"_{args.test}"
    res_dir, data = args.results_dir, args.data_dir

    docs = list(iter_documents(data / "clean" / f"{args.test}.txt"))
    evals = {
        n: json.loads((res_dir / f"eval_{n}{suffix}.json").read_text())
        for n in args.tok
    }
    npz = {n: np.load(res_dir / f"token_bits_{n}{suffix}.npz") for n in args.tok}
    bits_all = {n: npz[n]["bits"].astype(np.float64) for n in args.tok}
    ids_all = {n: npz[n]["ids"] for n in args.tok}
    toks = {n: Tok.load(n, data_dir=data) for n in args.tok}
    bpe = toks["bpe"]
    meta = json.loads((data / "tokenizers" / "akshara" / "meta.json").read_text())
    inventory = set(meta["inventory"])
    freq = train_counts(data / "clean" / "train.txt", args.train_chars)
    print(f"{len(freq):,} word types in the train sample", flush=True)

    D, B = len(docs), len(BUCKETS)
    chars, words = np.zeros((D, B)), np.zeros((D, B))
    bits = {n: np.zeros((D, B)) for n in args.tok}
    pos = dict.fromkeys(args.tok, 0)
    for d, doc in enumerate(docs):
        info = doc_words(doc, bpe.encode_with_spans(doc)[1], inventory)
        f = np.array([freq.get(w, 0) for w in info["words"]])
        member = np.stack(
            [
                np.ones(len(f), bool),
                info["conjunct"],
                info["bpe_cut"],
                info["rare"],
                *((lo <= f) & (f < hi) for lo, hi, _ in FREQ),
            ]
        ).astype(float)
        wlen = np.array([len(w) for w in info["words"]], float)
        k = len(member)
        chars[d, :k], chars[d, k] = member @ wlen, len(doc) - wlen.sum()
        words[d, :k] = member.sum(1)
        for n, tok in toks.items():
            ids, spans = tok.encode_with_spans(doc)
            p, q = pos[n], pos[n] + len(ids) + 1
            assert np.array_equal(ids_all[n][p:q], [*ids, tok.eos_id]), (n, d)
            owner = info["owner"][np.array([e - 1 for _, e in spans], dtype=int)]
            per_word, other = word_bits(len(f), owner, bits_all[n][p : q - 1])
            bits[n][d, :k], bits[n][d, k] = (
                member @ per_word,
                other + bits_all[n][q - 1],
            )
            pos[n] = q
    for arr in (chars, words, *bits.values()):
        arr[:, -1] = arr[:, 0] + arr[:, -2]  # total = all words + other
    for n in args.tok:
        assert pos[n] == len(ids_all[n]), n
        assert chars[:, -1].sum() == evals[n]["test_chars"]
        assert np.isclose(bits[n][:, -1].sum(), evals[n]["bits"], rtol=1e-6), n

    w = boot_weights(D, args.resamples, args.seed)
    rows = []
    for b, name in enumerate(BUCKETS):
        c = chars[:, b].sum()
        row = {"bucket": name, "words": int(words[:, b].sum()), "chars": int(c)}
        rows.append(row)
        if c == 0:  # empty bucket on this test set
            continue
        row["bpc"] = {n: bits[n][:, b].sum() / c for n in args.tok}
        row["diff_vs_bpe"] = {}
        for n in args.tok:
            if n == "bpe":
                continue
            delta = bits[n][:, b] - bits["bpe"][:, b]
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = (w @ delta) / (w @ chars[:, b])
            diff = delta.sum() / c
            row["diff_vs_bpe"][n] = {
                "diff": diff,
                "ci95": ci95(boot),
                "rel": diff / row["bpc"]["bpe"],
            }

    out = {
        "test_set": args.test,
        "tokenizers": args.tok,
        "docs": D,
        "train_sample_chars": args.train_chars,
        "resamples": args.resamples,
        "seed": args.seed,
        "buckets": rows,
    }
    (res_dir / f"buckets{suffix}.json").write_text(json.dumps(out, indent=1))
    others = [n for n in args.tok if n != "bpe"]
    md = [
        f"# Paired per-word BPC by bucket ({args.test}, {D} docs)",
        "",
        (
            "BPC here = bucket bits / codepoints of the bucket's words. A token's bits go to the word "
            "holding its last character. Differences vs bpe with a 95% paired bootstrap CI over "
            f"documents ({args.resamples} resamples). Train frequency counts words in the first "
            f"{args.train_chars:,} characters of train.txt."
        ),
        "",
        "| bucket | words | chars | "
        + " | ".join(f"BPC {n}" for n in args.tok)
        + "".join(f" | {n} - bpe [95% CI] | rel" for n in others)
        + " |",
        "|---|---|---|" + "---|" * len(args.tok) + "---|---|" * len(others),
    ]
    for r in rows:
        cells = [r["bucket"], f"{r['words']:,}", f"{r['chars']:,}"]
        if "bpc" not in r:
            md.append("| " + " | ".join(cells) + " |")
            continue
        cells += [f"{r['bpc'][n]:.4f}" for n in args.tok]
        for n in others:
            dd = r["diff_vs_bpe"][n]
            lo, hi = dd["ci95"]
            cells += [f"{dd['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}]", f"{dd['rel']:+.2%}"]
        md.append("| " + " | ".join(cells) + " |")
    (res_dir / f"buckets{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
