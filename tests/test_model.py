import mlx.core as mx
import mlx.optimizers as optim
import pytest
from mlx import nn

from marathi_tiny_lm.model import GPT, Config, loss_fn, param_counts

CFG = Config(vocab_size=97, d_model=64, n_layer=2, n_head=4, ctx_len=32)


@pytest.fixture
def model() -> GPT:
    mx.random.seed(0)
    return GPT(CFG)


def test_shape(model: GPT) -> None:
    ids = mx.random.randint(0, CFG.vocab_size, (3, CFG.ctx_len))
    assert model(ids).shape == (3, CFG.ctx_len, CFG.vocab_size)
    c = param_counts(model)
    assert c["embedding"] == CFG.vocab_size * CFG.d_model
    assert c["total"] == c["embedding"] + c["non_embedding"]


def test_causal(model: GPT) -> None:
    ids = mx.random.randint(0, CFG.vocab_size, (1, CFG.ctx_len))
    t = 20
    changed = ids.astype(mx.int32)
    changed[0, t] = (ids[0, t] + 1) % CFG.vocab_size
    a, b = model(ids), model(changed)
    assert mx.allclose(a[:, :t], b[:, :t], atol=1e-5).item()
    assert not mx.allclose(a[:, t:], b[:, t:], atol=1e-5).item()


def test_bf16_compute_dtype() -> None:
    mx.random.seed(0)
    m = GPT(CFG, compute_dtype=mx.bfloat16)
    ids = mx.random.randint(0, CFG.vocab_size, (1, 8))
    assert m(ids).dtype == mx.bfloat16
    assert m.embed.weight.dtype == mx.float32


def test_loss_decreases(model: GPT) -> None:
    ids = mx.random.randint(0, CFG.vocab_size, (4, CFG.ctx_len + 1))
    x, y = ids[:, :-1], ids[:, 1:]
    opt = optim.AdamW(learning_rate=3e-3)
    step = nn.value_and_grad(model, loss_fn)
    losses = []
    for _ in range(30):
        loss, grads = step(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
