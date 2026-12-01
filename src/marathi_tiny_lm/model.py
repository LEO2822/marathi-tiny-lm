"""Decoder-only GPT in MLX: tied embeddings, pre-norm RMSNorm, RoPE, causal SDPA, SwiGLU, no biases.

Weights stay float32. `compute_dtype=mx.bfloat16` casts activations and weights to bf16 inside the
forward pass only, so gradients and AdamW state stay float32 (mixed precision).
"""

import json
import math
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map_with_path


@dataclass
class Config:
    vocab_size: int
    d_model: int
    n_layer: int
    n_head: int
    ctx_len: int = 512

    @property
    def d_ff(self) -> int:
        # SwiGLU width 8/3 * d_model, rounded up to a multiple of 64
        return -(-8 * self.d_model // 3 // 64) * 64

    def to_dict(self) -> dict:
        return asdict(self)


class Linear(nn.Linear):
    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.astype(x.dtype).T


class RMSNorm(nn.RMSNorm):
    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.wqkv = Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.wo = Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        qkv = self.wqkv(x).reshape(B, T, 3, self.n_head, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        q, k = self.rope(q), self.rope(k)
        o = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask="causal"
        )
        return self.wo(o.transpose(0, 2, 1, 3).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.w1 = Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w3 = Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg: Config, compute_dtype: mx.Dtype = mx.float32):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.cfg = cfg
        self.compute_dtype = compute_dtype
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [Block(cfg) for _ in range(cfg.n_layer)]
        self.norm = RMSNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        # GPT-2 style: N(0, 0.02); residual output projections scaled by 1/sqrt(2 * n_layer)
        out_std = 0.02 / math.sqrt(2 * self.cfg.n_layer)

        def init(path: str, p: mx.array) -> mx.array:
            if p.ndim < 2:
                return p
            std = out_std if path.endswith(("wo.weight", "w2.weight")) else 0.02
            return mx.random.normal(p.shape) * std

        self.update(tree_map_with_path(init, self.parameters()))

    def __call__(self, ids: mx.array) -> mx.array:
        """ids [B, T] int -> logits [B, T, vocab] in compute_dtype."""
        x = self.embed(ids).astype(self.compute_dtype)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x @ self.embed.weight.astype(x.dtype).T


def loss_fn(model: GPT, x: mx.array, y: mx.array) -> mx.array:
    """Mean next-token cross entropy in nats, computed in float32."""
    return nn.losses.cross_entropy(model(x).astype(mx.float32), y, reduction="mean")


def param_counts(model: GPT) -> dict:
    total = sum(p.size for _, p in tree_flatten(model.parameters()))
    emb = model.embed.weight.size
    return {"total": total, "embedding": emb, "non_embedding": total - emb}


def make_train_step(model: GPT, optimizer: optim.Optimizer, grad_clip: float):
    """Compiled step(x, y) -> (loss, grad_norm). Call after any optimizer state is loaded."""
    optimizer.init(model.trainable_parameters())
    state = [model.state, optimizer.state]
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x: mx.array, y: mx.array):
        loss, grads = loss_and_grad(model, x, y)
        grads, norm = optim.clip_grad_norm(grads, grad_clip)
        optimizer.update(model, grads)
        return loss, norm

    return step, state


def load_trained(run_dir: Path) -> tuple[GPT, dict, int]:
    """Load the model weights of runs/<tok>/ckpt.safetensors written by scripts/05_train.py."""
    run_cfg = json.loads((run_dir / "config.json").read_text())
    dtype = getattr(mx, run_cfg["train"]["dtype"])
    model = GPT(Config(**run_cfg["model"]), compute_dtype=dtype)
    arrays, meta = mx.load(str(run_dir / "ckpt.safetensors"), return_metadata=True)
    weights = [
        (k.removeprefix("model."), v)
        for k, v in arrays.items()
        if k.startswith("model.")
    ]
    model.load_weights(weights, strict=True)
    model.eval()
    return model, run_cfg, int(meta["step"])
