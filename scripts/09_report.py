"""Collect results into results/summary.md and plot training curves to results/curves.png.

uv run scripts/09_report.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NAMES = ("bpe", "akshara")
LABEL = {"bpe": "A: standard BPE", "akshara": "B: akshara BPE"}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def plot(logs: dict[str, list[dict]]) -> None:
    plt.switch_backend("Agg")  # file output only, no GUI
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for name, rows in logs.items():
        bpc = [r["val_bpc_est"] for r in rows]
        axes[0].plot([r["tokens_seen"] / 1e6 for r in rows], bpc, label=LABEL[name])
        axes[1].plot([r["chars_seen"] / 1e6 for r in rows], bpc, label=LABEL[name])
    axes[0].set_xlabel("training tokens (M)")
    axes[1].set_xlabel("training characters seen (M, estimated)")
    axes[0].set_ylabel("validation bits per character")
    for ax in axes:
        ax.set_ylim(top=min(2.5, ax.get_ylim()[1]))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "curves.png", dpi=150)


def main() -> None:
    logs = {
        n: [
            json.loads(ln)
            for ln in (ROOT / "runs" / n / "log.jsonl").read_text().splitlines()
        ]
        for n in NAMES
    }
    plot(logs)
    ev = {n: load(RES / f"eval_{n}.json") for n in NAMES}
    evc = {n: load(RES / f"eval_{n}_test_clean.json") for n in NAMES}
    samples = load(RES / "samples.json")
    toks = {n: load(ROOT / "data" / "tokens" / n / "meta.json") for n in NAMES}
    for n in NAMES:
        assert ev[n]["final"] and evc[n]["final"], f"{n} checkpoint is not final"

    rows = [
        ("Test BPC, full test set (lower is better)", lambda n: f"{ev[n]['bpc']:.4f}"),
        ("Test BPC, decontaminated test set", lambda n: f"{evc[n]['bpc']:.4f}"),
        ("Tokens per character (test)", lambda n: f"{ev[n]['tokens_per_char']:.4f}"),
        ("Nats per token (test)", lambda n: f"{ev[n]['nats_per_token']:.4f}"),
        (
            "Broken-akshara rate, tokenizer (test)",
            lambda n: f"{ev[n]['broken_akshara']['rate']:.3%}",
        ),
        (
            "Malformed-akshara rate, generated text",
            lambda n: f"{samples[n]['malformed']['rate']:.4%}",
        ),
        ("Training tokens", lambda n: f"{logs[n][-1]['tokens_seen'] / 1e6:.0f}M"),
        (
            "Training characters seen (est.)",
            lambda n: f"{logs[n][-1]['chars_seen'] / 1e6:.0f}M",
        ),
        ("Train split tokens", lambda n: f"{toks[n]['train']['tokens'] / 1e6:.0f}M"),
        (
            "Training time (h)",
            lambda n: f"{(logs[n][-1]['time'] - logs[n][0]['time']) / 3600:.2f}",
        ),
    ]
    md = ["| metric | A: standard BPE | B: akshara BPE |", "|---|---|---|"]
    md += [f"| {label} | {f('bpe')} | {f('akshara')} |" for label, f in rows]
    human = samples["human"]["malformed"]["rate"]
    full = samples["human_full_test"]["malformed"]["rate"]
    md += [
        "",
        (
            f"Human text malformed-akshara rate: {human:.4%} on a matched sample, "
            f"{full:.4%} on the full test set."
        ),
    ]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
