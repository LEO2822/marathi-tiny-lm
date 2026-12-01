"""Throughput benchmark of the real compiled train step (grad, clip, AdamW) on random tokens.

uv run scripts/bench.py            -> prints a table and writes results/bench.json
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim

from marathi_tiny_lm.model import GPT, Config, make_train_step, param_counts

ROOT = Path(__file__).resolve().parents[1]
SIZES = [(512, 8), (640, 10), (768, 12)]  # (d_model, n_layer), head_dim 64
BATCHES = [16, 32, 64]
DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16}


def bench(
    d: int, n_layer: int, batch: int, dtype: str, steps: int, ctx: int = 512
) -> dict:
    mx.random.seed(0)
    cfg = Config(16384, d, n_layer, d // 64, ctx)
    model = GPT(cfg, compute_dtype=DTYPES[dtype])
    opt = optim.AdamW(learning_rate=1e-4, betas=[0.9, 0.95], weight_decay=0.1)
    step, state = make_train_step(model, opt, 1.0)
    ids = mx.random.randint(0, cfg.vocab_size, (batch, ctx + 1))
    x, y = ids[:, :-1], ids[:, 1:]
    mx.eval(x, y, state)
    mx.clear_cache()
    mx.reset_peak_memory()
    for _ in range(3):  # compile + warmup, not timed
        mx.eval(state, step(x, y))
    t = time.perf_counter()
    for _ in range(steps):
        mx.eval(state, step(x, y))
    dt = (time.perf_counter() - t) / steps
    return {
        "d_model": d,
        "n_layer": n_layer,
        "batch": batch,
        "dtype": dtype,
        "params_M": round(param_counts(model)["total"] / 1e6, 1),
        "non_emb_M": round(param_counts(model)["non_embedding"] / 1e6, 1),
        "step_s": round(dt, 4),
        "tok_per_s": round(batch * ctx / dt),
        "peak_GB": round(mx.get_peak_memory() / 1e9, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--dtypes", nargs="+", default=list(DTYPES))
    args = ap.parse_args()
    rows = []
    print("d_model n_layer batch dtype     params_M non_emb_M step_s  tok/s    peak_GB")
    for (d, n), b, dt in itertools.product(SIZES, BATCHES, args.dtypes):
        r = bench(d, n, b, dt, args.steps)
        rows.append(r)
        print(
            f"{d:7} {n:7} {b:5} {dt:9} {r['params_M']:8} {r['non_emb_M']:9} {r['step_s']:6.3f} "
            f"{r['tok_per_s']:8,} {r['peak_GB']:7}",
            flush=True,
        )
    out = ROOT / "results" / "bench.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
