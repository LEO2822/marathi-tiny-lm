"""Train one tiny Marathi GPT on data/tokens/<tok>/train.bin. Resumable, time-boxed.

Batch offsets come from np.random.default_rng([seed, step]) and the LR from the optimizer step,
so both tokenizers see the same batch logic and a resumed run continues exactly.

  uv run scripts/05_train.py --tok bpe --tokens 3e8
  uv run scripts/05_train.py --tok bpe --tokens 3e8 --resume --max-minutes 110
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from marathi_tiny_lm.model import GPT, Config, loss_fn, make_train_step, param_counts

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 16384  # DESIGN.md rule 1, same for both tokenizers
DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16}
# args that may change between chunks of one run; everything else must match on --resume
VOLATILE = {"resume", "max_minutes"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, choices=["bpe", "akshara", "akshara_v2"])
    ap.add_argument("--tokens", type=float, required=True, help="total training tokens")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layer", type=int, default=8)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bfloat16")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-tokens", type=int, default=2**20)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--data-dir", type=Path, default=None, help="default data/tokens/<tok>"
    )
    ap.add_argument("--run-dir", type=Path, default=None, help="default runs/<tok>")
    args = ap.parse_args()
    args.data_dir = args.data_dir or ROOT / "data" / "tokens" / args.tok
    args.run_dir = args.run_dir or ROOT / "runs" / args.tok
    return args


def read_counts(data_dir: Path) -> dict | None:
    """meta.json from 04_encode.py: {"train"|"val"|"test": {"documents", "chars", "tokens"}}."""
    try:
        c = json.loads((data_dir / "meta.json").read_text())
        return {s: (int(c[s]["tokens"]), int(c[s]["chars"])) for s in ("train", "val")}
    except (OSError, KeyError, TypeError, ValueError) as e:
        print(
            f"warning: no usable meta.json in {data_dir} ({e!r}); BPC and chars logged as null"
        )
        return None


def get_batch(data: np.ndarray, seed: int, step: int, batch: int, ctx: int):
    rng = np.random.default_rng([seed, step])
    offs = rng.integers(0, len(data) - ctx - 1, size=batch)
    w = np.stack([data[o : o + ctx + 1] for o in offs]).astype(np.int32)
    return mx.array(w[:, :-1]), mx.array(w[:, 1:])


def evaluate(
    model: GPT, data: np.ndarray, ctx: int, batch: int, max_tokens: int
) -> float:
    """Mean nats/token over fixed non-overlapping windows from the start of val.bin."""
    n_win = min(max_tokens, len(data) - 1) // ctx
    w = data[: n_win * ctx + 1]
    x_all = np.lib.stride_tricks.sliding_window_view(w, ctx + 1)[::ctx].astype(np.int32)
    total = 0.0
    for i in range(0, n_win, batch):
        xb = mx.array(x_all[i : i + batch])
        nll = loss_fn(model, xb[:, :-1], xb[:, 1:]) * xb[:, 1:].size
        total += nll.item()
    return total / (n_win * ctx)


def save_ckpt(path: Path, model: GPT, opt: optim.Optimizer) -> int:
    arrays = {f"model.{k}": v for k, v in tree_flatten(model.parameters())}
    arrays |= {f"opt.{k}": v for k, v in tree_flatten(opt.state)}
    mx.eval(arrays)
    step = int(opt.step.item())
    tmp = path.with_name("tmp_" + path.name)
    mx.save_safetensors(str(tmp), arrays, metadata={"step": str(step)})
    os.replace(tmp, path)
    return step


def load_ckpt(path: Path, model: GPT, opt: optim.Optimizer) -> int:
    arrays = mx.load(str(path))
    split = {
        p: [(k[len(p) + 1 :], v) for k, v in arrays.items() if k.startswith(p + ".")]
        for p in ("model", "opt")
    }
    model.load_weights(split["model"], strict=True)
    opt.state = tree_unflatten(split["opt"])
    return int(opt.step.item())


def main() -> None:
    args = parse_args()
    train = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    counts = read_counts(args.data_dir)
    assert max(train.max(), val.max()) < VOCAB, "token id >= vocab size"

    cfg = Config(VOCAB, args.d_model, args.n_layer, args.n_head, args.ctx_len)
    tokens_per_step = args.batch * args.ctx_len
    steps = int(args.tokens) // tokens_per_step
    assert args.warmup < steps, f"warmup {args.warmup} >= steps {steps}"
    run_cfg = {
        "model": cfg.to_dict(),
        "train": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in VOLATILE
        },
        "steps": steps,
    }

    args.run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.run_dir / "ckpt.safetensors"
    cfg_path, log_path = args.run_dir / "config.json", args.run_dir / "log.jsonl"
    if ckpt.exists() and not args.resume:
        sys.exit(
            f"{ckpt} exists; pass --resume to continue or delete {args.run_dir} to restart"
        )

    mx.random.seed(args.seed)
    model = GPT(cfg, compute_dtype=DTYPES[args.dtype])
    lr = optim.join_schedules(
        [
            optim.linear_schedule(0.0, args.lr, args.warmup),
            optim.cosine_decay(args.lr, steps - args.warmup, 0.1 * args.lr),
        ],
        [args.warmup],
    )
    opt = optim.AdamW(
        learning_rate=lr, betas=[0.9, 0.95], weight_decay=args.weight_decay
    )

    start = 0
    if args.resume and ckpt.exists():
        saved = json.loads(cfg_path.read_text())
        saved_train = {k: v for k, v in saved["train"].items() if k not in VOLATILE}
        if saved_train != run_cfg["train"] or saved["model"] != run_cfg["model"]:
            sys.exit(f"config mismatch with {cfg_path}; refusing to resume")
        start = load_ckpt(ckpt, model, opt)
        # drop log lines written after the checkpoint (a crash between log and save)
        if log_path.exists():
            lines = [
                ln
                for ln in log_path.read_text().splitlines()
                if json.loads(ln)["step"] <= start
            ]
            log_path.write_text("".join(ln + "\n" for ln in lines))
        print(f"resumed at step {start}/{steps}")
    else:
        run_cfg["params"] = param_counts(model)
        cfg_path.write_text(json.dumps(run_cfg, indent=1))
        log_path.unlink(missing_ok=True)
    print(json.dumps(run_cfg))

    train_step, state = make_train_step(model, opt, args.grad_clip)
    chars_per_tok = counts["train"][1] / counts["train"][0] if counts else None

    def log_eval(
        step: int, train_losses: list[float], gnorm: float, tok_s: float
    ) -> None:
        val_nats = evaluate(model, val, args.ctx_len, args.batch, args.eval_tokens)
        rec = {
            "step": step,
            "tokens_seen": step * tokens_per_step,
            "chars_seen": round(step * tokens_per_step * chars_per_tok)
            if counts
            else None,
            "train_loss": sum(train_losses) / len(train_losses)
            if train_losses
            else None,
            "val_loss": val_nats,
            "val_bpc_est": val_nats * counts["val"][0] / counts["val"][1] / math.log(2)
            if counts
            else None,
            "lr": lr(mx.array(step)).item(),
            "grad_norm": gnorm,
            "tok_per_s": tok_s,
            "time": time.time(),
        }
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    t0 = t_last = time.time()
    losses: list[float] = []
    gnorm, tok_s, last_step, reason = float("nan"), 0.0, start, "done"
    step = start
    try:
        while step < steps:
            x, y = get_batch(train, args.seed, step, args.batch, args.ctx_len)
            loss, norm = train_step(x, y)
            mx.eval(state, loss, norm)
            loss_v = loss.item()
            if not math.isfinite(loss_v):
                sys.exit(f"non-finite loss at step {step}; not saving")
            losses.append(loss_v)
            gnorm = norm.item()
            step += 1
            if step % 100 == 0 or step == steps:
                tok_s = (step - last_step) * tokens_per_step / (time.time() - t_last)
                print(
                    f"step {step}/{steps} loss {loss_v:.4f} gnorm {gnorm:.3f} {tok_s:,.0f} tok/s",
                    flush=True,
                )
                t_last, last_step = time.time(), step
            if step % args.eval_every == 0 or step == steps:
                log_eval(step, losses, gnorm, tok_s)
                losses = []
                t_last, last_step = time.time(), step  # exclude eval time from tok/s
            if step % args.ckpt_every == 0:
                save_ckpt(ckpt, model, opt)
            if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
                reason = "max-minutes"
                break
    except KeyboardInterrupt:
        reason = "interrupted"
    saved = save_ckpt(ckpt, model, opt)
    print(f"{reason}: saved step {saved}/{steps} to {ckpt}")


if __name__ == "__main__":
    main()
