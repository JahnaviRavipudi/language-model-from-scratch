import math

import pytest
import torch
import torch.nn.functional as F

from transformer_lm.model import TransformerConfig, TransformerLM, sinusoidal_position_encoding
from transformer_lm.train import (
    cross_entropy_from_logits,
    get_batch,
    load_checkpoint,
    save_checkpoint,
    train_step,
)

CFG = TransformerConfig(
    vocab_size=64, max_seq_len=32, n_layers=2, n_heads=4, d_model=32, d_ff=64, dropout=0.0
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TransformerLM(CFG).eval()


def test_logits_shape(model):
    x = torch.randint(0, CFG.vocab_size, (3, 10))
    assert model(x).shape == (3, 10, CFG.vocab_size)


def test_future_tokens_do_not_change_past_logits(model):
    x = torch.randint(0, CFG.vocab_size, (2, 16))
    changed = x.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % CFG.vocab_size
    with torch.no_grad():
        a, b = model(x), model(changed)
    torch.testing.assert_close(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_rejects_sequences_longer_than_context(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, CFG.max_seq_len + 1, dtype=torch.long))


def test_position_encoding_matches_formula():
    pe = sinusoidal_position_encoding(5, 8)[0]
    assert pe.shape == (5, 8)
    assert pe[3, 2].item() == pytest.approx(math.sin(3 / 10000 ** (2 / 8)), abs=1e-6)
    assert pe[3, 3].item() == pytest.approx(math.cos(3 / 10000 ** (2 / 8)), abs=1e-6)


def test_cross_entropy_matches_pytorch():
    logits = torch.randn(2, 5, 7)
    targets = torch.randint(0, 7, (2, 5))
    expected = F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1))
    torch.testing.assert_close(cross_entropy_from_logits(logits, targets), expected)


def test_get_batch_targets_are_shifted_by_one():
    tokens = torch.arange(100)
    x, y = get_batch(tokens, batch_size=4, seq_len=8, device="cpu")
    assert x.shape == y.shape == (4, 8)
    torch.testing.assert_close(y, x + 1)


def test_greedy_generation_is_deterministic(model):
    prompt = torch.randint(0, CFG.vocab_size, (1, 4))
    a = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    b = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert a.shape == (1, 10)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[:, :4], prompt)


def test_generation_can_run_past_context_length(model):
    prompt = torch.randint(0, CFG.vocab_size, (1, CFG.max_seq_len))
    out = model.generate(prompt, max_new_tokens=5, temperature=1.0, top_k=5)
    assert out.shape == (1, CFG.max_seq_len + 5)


def test_model_can_overfit_a_tiny_sequence():
    torch.manual_seed(0)
    model = TransformerLM(CFG)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    tokens = torch.arange(CFG.vocab_size).repeat(4)
    x, y = get_batch(tokens, batch_size=8, seq_len=16, device="cpu")
    first = train_step(model, opt, x, y)
    for _ in range(150):
        last = train_step(model, opt, x, y)
    assert last < first / 4


def test_checkpoint_round_trip(tmp_path, model):
    opt = torch.optim.Adam(model.parameters())
    path = tmp_path / "ckpt.pt"
    save_checkpoint(str(path), model, opt, step=7, config=CFG)

    torch.manual_seed(1)
    restored = TransformerLM(CFG).eval()
    info = load_checkpoint(str(path), restored)
    assert info["step"] == 7
    x = torch.randint(0, CFG.vocab_size, (1, 8))
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x))
