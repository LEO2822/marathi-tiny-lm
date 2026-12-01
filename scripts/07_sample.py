"""Sample both models with the same prompts, temperature, top-k, seeds and character count, then
compare malformed-akshara rates with human test text (DESIGN.md rule 7).

EOS is masked during sampling for both models, so every continuation reaches the character count.
The human floor uses the same number of chunks of the same length, each from a test document start.

  uv run scripts/07_sample.py
"""

import argparse
import json
from pathlib import Path
from unicodedata import normalize

import mlx.core as mx

from marathi_tiny_lm.akshara import malformed_akshara_rate
from marathi_tiny_lm.model import GPT, load_trained
from marathi_tiny_lm.tok import NAMES, Tok, iter_documents

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    "महाराष्ट्र हे भारतातील",
    "पुणे शहराचा इतिहास",
    "छत्रपती शिवाजी महाराजांनी",
    "आज सकाळपासून मुसळधार पाऊस",
    "मराठी भाषेतील साहित्य",
    "शेतकऱ्यांच्या समस्यांवर",
    "विज्ञान आणि तंत्रज्ञानाच्या क्षेत्रात",
    "गणेशोत्सवाच्या काळात",
    "मुंबईतील लोकल प्रवास",
    "शाळेत शिकत असताना मला",
]


def sample(
    model: GPT, tok: Tok, prompt: str, n_chars: int, temp: float, top_k: int, ctx: int
) -> str:
    ids = tok.encode(prompt)
    assert tok.decode(ids) == prompt
    while True:
        for _ in range(16):
            logits = model(mx.array([ids[-ctx:]]))[0, -1].astype(mx.float32) / temp
            logits[tok.eos_id] = -mx.inf
            kth = mx.sort(logits)[-top_k]
            logits = mx.where(logits < kth, -mx.inf, logits)
            ids.append(mx.random.categorical(logits).item())
        text = tok.decode(ids)
        assert text.startswith(prompt)
        # margin of 8 chars: the tail may be an unfinished byte-fallback sequence
        if len(text) - len(prompt) >= n_chars + 8:
            return text[len(prompt) : len(prompt) + n_chars]


def malformed_total(texts, starts=None) -> dict:
    """Score each text on its own, so samples are never glued. For samples the text is prompt +
    continuation and `starts` holds the prompt lengths: only clusters reaching into generated text
    count, and a continuation that starts with a mark still attaches to the prompt's last akshara."""
    texts = list(texts)
    starts = starts or [0] * len(texts)
    rs = [malformed_akshara_rate(t, s) for t, s in zip(texts, starts, strict=True)]
    bad, total = sum(r["malformed"] for r in rs), sum(r["total"] for r in rs)
    return {"malformed": bad, "total": total, "rate": bad / total if total else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chars", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=3, help="samples per prompt")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    prompts = [normalize("NFC", p) for p in PROMPTS]

    out = {"settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)}}
    out["prompts"] = prompts
    sample_prompts = [p for p in prompts for _ in range(args.samples)]
    for name in NAMES:
        model, run_cfg, step = load_trained(args.runs_root / name)
        tok = Tok.load(name, data_dir=args.data_dir)
        texts = []
        for i, p in enumerate(prompts):
            for j in range(args.samples):
                # same seed per (prompt, sample) for both models
                mx.random.seed(args.seed + 1000 * i + j)
                texts.append(
                    sample(
                        model,
                        tok,
                        p,
                        args.n_chars,
                        args.temp,
                        args.top_k,
                        run_cfg["model"]["ctx_len"],
                    )
                )
        out[name] = {
            "step": step,
            "samples": texts,
            "malformed": malformed_total(
                [p + t for p, t in zip(sample_prompts, texts, strict=True)],
                [len(p) for p in sample_prompts],
            ),
        }
        print(name, out[name]["malformed"], flush=True)

    n = len(prompts) * args.samples
    docs = iter_documents(args.data_dir / "clean" / "test.txt")
    chunks = [d[: args.n_chars] for d in docs if len(d) >= args.n_chars][:n]
    assert len(chunks) == n
    out["human"] = {
        "samples": chunks,
        "malformed": malformed_total(chunks),
    }
    all_docs = iter_documents(args.data_dir / "clean" / "test.txt")
    out["human_full_test"] = {"malformed": malformed_total(all_docs)}

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "samples.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False)
    )
    md = ["# Samples", "", f"Settings: `{json.dumps(out['settings'])}`", ""]
    md += ["| text | malformed | aksharas | rate |", "|---|---|---|---|"]
    for key in (*NAMES, "human", "human_full_test"):
        m = out[key]["malformed"]
        md.append(f"| {key} | {m['malformed']} | {m['total']} | {m['rate']:.5f} |")
    for i, p in enumerate(prompts):
        md += ["", f"## {i + 1}. {p}"]
        for name in NAMES:
            md += ["", f"**{name}**", "", p + out[name]["samples"][i * args.samples]]
    (args.results_dir / "samples.md").write_text("\n".join(md) + "\n")
    print((args.results_dir / "samples.md").read_text()[:1500])


if __name__ == "__main__":
    main()
