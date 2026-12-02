"""Sample both models with the same prompts, temperature, top-k, seeds and character count, then
compare malformed-akshara rates with human test text (DESIGN.md rule 7).

EOS is masked during sampling for both models, so every continuation reaches the character count.
The human floor uses the same number of chunks of the same length, each from a test document start.

  uv run scripts/07_sample.py
  uv run scripts/07_sample.py --scaled 1000     # scaled check only, see scaled() below
  uv run scripts/07_sample.py --prompt "महाराष्ट्रातील शेतकरी" --n-chars 300 --tok akshara_v2
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize

import mlx.core as mx
import numpy as np

from marathi_tiny_lm.akshara import _MALFORMED, GRAPHEMES, malformed_akshara_rate
from marathi_tiny_lm.analysis import boot_weights, ci95
from marathi_tiny_lm.model import GPT, load_trained
from marathi_tiny_lm.tok import Tok, iter_documents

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


def last_logits(model: GPT, x: mx.array) -> mx.array:
    """GPT.__call__ for the last position only: [B, T] ids -> [B, vocab] float32 logits."""
    h = model.embed(x).astype(model.compute_dtype)
    for layer in model.layers:
        h = layer(h)
    h = model.norm(h[:, -1])
    return (h @ model.embed.weight.astype(h.dtype).T).astype(mx.float32)


def generate(
    model: GPT,
    tok: Tok,
    prompts: list[str],
    keys: list[int],
    n_chars: int,
    temp: float,
    top_k: int,
    ctx: int,
) -> list[str]:
    """Continue prompts of equal token length in lockstep, so no padding or mask is needed.

    Gumbel-max sampling: row i draws its noise at step t from PRNG key (keys[i], t), so a prompt
    gets the same noise whatever batch it is in. bf16 logits can still differ with batch shape
    and flip a token now and then.
    EOS is masked; top_k 0 means no top-k. Returns the first n_chars generated characters.
    """
    ids = [tok.encode(p) for p in prompts]
    assert len({len(x) for x in ids}) == 1
    assert all(tok.decode(x) == p for x, p in zip(ids, prompts, strict=True))
    x, rows, out, t = mx.array(ids), list(range(len(prompts))), [""] * len(prompts), 0
    noise = mx.vmap(lambda k: mx.random.gumbel((model.cfg.vocab_size,), key=k))
    while rows:
        for _ in range(16):
            logits = last_logits(model, x[:, -ctx:]) / temp
            logits[:, tok.eos_id] = -mx.inf
            if top_k:
                kth = mx.sort(logits, axis=-1)[:, -top_k, None]
                logits = mx.where(logits < kth, -mx.inf, logits)
            key = mx.array([[keys[i], t] for i in rows], dtype=mx.uint32)
            nxt = mx.argmax(logits + noise(key), axis=-1)
            x = mx.concatenate([x, nxt[:, None].astype(x.dtype)], axis=1)
            t += 1
        keep = []
        for j, row in enumerate(np.array(x).tolist()):
            i, text = rows[j], tok.decode(row)
            assert text.startswith(prompts[i])
            # margin of 8 chars: the tail may be an unfinished byte-fallback sequence
            if len(text) - len(prompts[i]) >= n_chars + 8:
                out[i] = text[len(prompts[i]) : len(prompts[i]) + n_chars]
            else:
                keep.append(j)
        rows = [rows[j] for j in keep]
        if keep:
            x = x[mx.array(keep)]
    return out


def generate_all(model, tok, prompts, keys, batch, **kw) -> list[str]:
    """Group prompts by token length, run each group in chunks of `batch` rows."""
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[len(tok.encode(p))].append(i)
    out = [""] * len(prompts)
    for idx in groups.values():
        for c in range(0, len(idx), batch):
            part = idx[c : c + batch]
            texts = generate(
                model, tok, [prompts[i] for i in part], [keys[i] for i in part], **kw
            )
            for i, text in zip(part, texts, strict=True):
                out[i] = text
    return out


def malformed_total(texts, starts=None) -> dict:
    """Score each text on its own, so samples are never glued. For samples the text is prompt +
    continuation and `starts` holds the prompt lengths: only clusters reaching into generated text
    count, and a continuation that starts with a mark still attaches to the prompt's last akshara."""
    texts = list(texts)
    starts = starts or [0] * len(texts)
    rs = [malformed_akshara_rate(t, s) for t, s in zip(texts, starts, strict=True)]
    bad, total = sum(r["malformed"] for r in rs), sum(r["total"] for r in rs)
    return {"malformed": bad, "total": total, "rate": bad / total if total else 0.0}


SETTINGS = [(0.8, 50), (1.0, 0)]  # (temperature, top-k); top-k 0 = none


def prefixes(docs, n: int, prefix_chars: int, n_chars: int) -> list[tuple[str, str]]:
    """(prompt, human continuation) from the first n documents that fit. The prompt ends where the
    last whitespace run starting at or before prefix_chars begins (no trailing space, at least
    prefix_chars // 2 chars). The human continuation is the next n_chars of the real document."""
    out = []
    for d in docs:
        runs = [m.start() for m in re.finditer(r"\s+", d[: prefix_chars + 1])]
        if runs and runs[-1] >= prefix_chars // 2 and len(d) >= runs[-1] + n_chars:
            out.append((d[: runs[-1]], d[runs[-1] : runs[-1] + n_chars]))
            if len(out) == n:
                break
    assert len(out) == n, f"only {len(out)} documents fit"
    return out


def per_prompt(prompts: list[str], conts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Malformed and total akshara counts per prompt, scoring only the continuation."""
    rs = [
        malformed_akshara_rate(p + c, len(p))
        for p, c in zip(prompts, conts, strict=True)
    ]
    return np.array([r["malformed"] for r in rs], float), np.array(
        [r["total"] for r in rs], float
    )


def flagged(prompt: str, cont: str, width: int = 25) -> str | None:
    """The first malformed akshara of the continuation with some context, marked ⟦like this⟧."""
    text = normalize("NFC", prompt + cont)
    for m in GRAPHEMES.finditer(text):
        if m.end() > len(prompt) and _MALFORMED.search(m[0]):
            left = text[max(len(prompt), m.start() - width) : m.start()]
            snippet = f"{left}⟦{m[0]}⟧{text[m.end() : m.end() + width]}"
            return snippet.replace("\n", "⏎")  # one line per markdown bullet
    return None


def scaled(args) -> None:
    """Malformed aksharas per 10,000 generated, on --scaled prompts from decontaminated test docs.

    Prompts are character prefixes cut at a word boundary, the same text for every tokenizer.
    Their token lengths differ, so prompts are grouped by token length per tokenizer and each
    group runs in lockstep (see generate). Left padding would need an attention mask the model
    does not take. CIs: 95% bootstrap over prompts, paired across arms.
    """
    docs = iter_documents(args.data_dir / "clean" / f"{args.test}.txt")
    pairs = prefixes(docs, args.scaled, args.prefix_chars, args.scaled_chars)
    prompts, human = [p for p, _ in pairs], [h for _, h in pairs]
    w = boot_weights(len(prompts), 1000, args.seed)
    kw = {"n_chars": args.scaled_chars}

    def summary(bad, tot, ref=None) -> dict:
        r = {
            "malformed": int(bad.sum()),
            "aksharas": int(tot.sum()),
            "per10k": 1e4 * bad.sum() / tot.sum(),
            "ci95": ci95(1e4 * (w @ bad) / (w @ tot)),
        }
        if ref is not None:  # paired difference vs bpe
            rb, rt = ref
            r["diff_vs_bpe"] = r["per10k"] - 1e4 * rb.sum() / rt.sum()
            r["diff_ci95"] = ci95(1e4 * ((w @ bad) / (w @ tot) - (w @ rb) / (w @ rt)))
        return r

    out = {
        "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        "prompts": len(prompts),
        "human": summary(*per_prompt(prompts, human)),
    }
    texts = {"prompts": prompts, "human": human}
    labels = [f"temp {temp}, top-k {top_k or 'none'}" for temp, top_k in SETTINGS]
    counts = {label: {} for label in labels}  # paired per-prompt counts per arm
    out["runs"] = {label: {} for label in labels}
    n_gen = len(prompts) * args.scaled_chars
    for name in args.tok:
        model, run_cfg, step = load_trained(args.runs_root / name)
        tok = Tok.load(name, data_dir=args.data_dir)
        kw["ctx"] = run_cfg["model"]["ctx_len"]
        for s, ((temp, top_k), label) in enumerate(zip(SETTINGS, labels, strict=True)):
            keys = [args.seed + 1_000_000 * s + i for i in range(len(prompts))]
            kw |= {"temp": temp, "top_k": top_k}
            pilot = args.pilot if s == 0 and name == args.tok[0] else 0
            if pilot:  # same function and keys, one prompt at a time
                t0 = time.perf_counter()
                single = [
                    generate(model, tok, [p], [key], **kw)[0]
                    for p, key in zip(prompts[:pilot], keys[:pilot], strict=True)
                ]
                one_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            conts = generate_all(model, tok, prompts, keys, args.batch, **kw)
            sec = time.perf_counter() - t0
            if pilot:
                out["pilot"] = {
                    "tok": name,
                    "prompts": pilot,
                    "one_at_a_time_chars_per_s": pilot * args.scaled_chars / one_s,
                    "batched_chars_per_s": n_gen / sec,
                    "batch_vs_single_mismatches": sum(
                        a != b for a, b in zip(single, conts[:pilot], strict=True)
                    ),
                }
            counts[label][name] = per_prompt(prompts, conts)
            texts[f"{name} | {label}"] = conts
            r = summary(
                *counts[label][name],
                counts[label].get("bpe") if name != "bpe" else None,
            )
            r |= {"step": step, "seconds": sec, "chars_per_s": n_gen / sec}
            r["examples"] = [
                f for p, c in zip(prompts, conts, strict=True) if (f := flagged(p, c))
            ][:5]
            out["runs"][label][name] = r
            print(
                name,
                label,
                {k: r[k] for k in ("per10k", "ci95", "seconds")},
                flush=True,
            )

    md = [
        f"# Malformed aksharas, scaled ({len(prompts)} prompts x {args.scaled_chars} chars)",
        "",
        (
            f"Prompts: prefixes of {args.test} documents cut at a word boundary (<= "
            f"{args.prefix_chars} chars), identical for every arm and seeded per prompt. Human floor: "
            "the real continuations of the same prefixes. 95% CIs: bootstrap over prompts (1,000), "
            "differences paired."
        ),
        "",
    ]
    h = out["human"]
    for label, run in out["runs"].items():
        md += [
            f"## {label}",
            "",
            "| text | malformed | aksharas | per 10k [95% CI] | vs bpe [95% CI] |",
        ]
        md.append("|---|---|---|---|---|")
        for name, r in run.items():
            d = (
                f"{r['diff_vs_bpe']:+.2f} [{r['diff_ci95'][0]:+.2f}, {r['diff_ci95'][1]:+.2f}]"
                if "diff_vs_bpe" in r
                else ""
            )
            md.append(
                f"| {name} | {r['malformed']} | {r['aksharas']:,} | {r['per10k']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] | {d} |"
            )
        md.append(
            f"| human | {h['malformed']} | {h['aksharas']:,} | {h['per10k']:.2f} [{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}] | |"
        )
        for name, r in run.items():
            md += ["", f"Flagged {name} examples:", ""] + [
                f"- {e}" for e in r["examples"]
            ]
        md.append("")
    if "pilot" in out:
        pl = out["pilot"]
        md.append(
            f"Throughput ({pl['tok']}): one prompt at a time {pl['one_at_a_time_chars_per_s']:.0f} chars/s "
            f"on {pl['prompts']} prompts; batched {pl['batched_chars_per_s']:.0f} chars/s; "
            f"{pl['batch_vs_single_mismatches']} of {pl['prompts']} pilot samples differ between the two."
        )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "malformed_scaled.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False)
    )
    (args.results_dir / "malformed_scaled_samples.json").write_text(
        json.dumps(texts, ensure_ascii=False)
    )
    (args.results_dir / "malformed_scaled.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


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
    ap.add_argument("--tok", nargs="+", default=["bpe", "akshara"])
    ap.add_argument(
        "--scaled", type=int, default=0, help="prompts for the scaled check"
    )
    ap.add_argument("--scaled-chars", type=int, default=300)
    ap.add_argument("--prefix-chars", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--pilot", type=int, default=16, help="prompts in the timing pilot")
    ap.add_argument("--test", default="test_clean")
    ap.add_argument(
        "--prompt", help="print continuations of this text; writes no files"
    )
    args = ap.parse_args()
    if args.scaled:
        return scaled(args)
    if args.prompt:
        p = normalize("NFC", args.prompt)
        for name in args.tok:
            model, run_cfg, _ = load_trained(args.runs_root / name)
            tok = Tok.load(name, data_dir=args.data_dir)
            mx.random.seed(args.seed)
            for _ in range(args.samples):
                ctx = run_cfg["model"]["ctx_len"]
                text = sample(model, tok, p, args.n_chars, args.temp, args.top_k, ctx)
                print(f"[{name}] {p}{text}\n", flush=True)
        return None
    prompts = [normalize("NFC", p) for p in PROMPTS]

    out = {"settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)}}
    out["prompts"] = prompts
    sample_prompts = [p for p in prompts for _ in range(args.samples)]
    for name in args.tok:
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
    for key in (*args.tok, "human", "human_full_test"):
        m = out[key]["malformed"]
        md.append(f"| {key} | {m['malformed']} | {m['total']} | {m['rate']:.5f} |")
    for i, p in enumerate(prompts):
        md += ["", f"## {i + 1}. {p}"]
        for name in args.tok:
            md += ["", f"**{name}**", "", p + out[name]["samples"][i * args.samples]]
    (args.results_dir / "samples.md").write_text("\n".join(md) + "\n")
    print((args.results_dir / "samples.md").read_text()[:1500])


if __name__ == "__main__":
    main()
