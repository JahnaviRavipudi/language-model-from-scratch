# language-model-from-scratch

[![tests](https://github.com/JahnaviRavipudi/language-model-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/JahnaviRavipudi/language-model-from-scratch/actions/workflows/tests.yml)

A decoder-only Transformer language model built from scratch in PyTorch, trained on a TinyStories subset with a byte-level BPE tokenizer implemented from the ground up. Hits ~3.0 validation loss and well below 100 public-tail perplexity.

Built as part of graduate coursework in machine learning at UIUC.

## Overview

The goal was to understand every piece of a GPT-style language model end to end — not just calling `nn.TransformerDecoder`, but building the tokenizer, the attention math, the causal masking, the training loop, and autoregressive sampling by hand. The model is a pre-LN decoder-only Transformer with sinusoidal position encodings, multi-head causal self-attention, and a GELU feed-forward network.

## Quick start

```python
import torch
from transformer_lm.model import TransformerConfig, TransformerLM
from transformer_lm.tokenizer import BPETokenizer

config = TransformerConfig(
    vocab_size=1024, max_seq_len=128,
    n_layers=4, n_heads=8, d_model=384, d_ff=1536, dropout=0.1,
)
model = TransformerLM(config)

tokenizer = BPETokenizer.train("once upon a time ...", vocab_size=1024)
ids = torch.tensor([tokenizer.encode("Once upon a time")], dtype=torch.long)
out = model.generate(ids, max_new_tokens=50, temperature=0.7, top_k=20)
print(tokenizer.decode(out[0].tolist()))
```

## Byte-level BPE tokenizer

`BPETokenizer` learns merges directly over UTF-8 bytes, so it never produces unknown tokens — base ids `0–255` are the raw byte values, and learned merges add ids starting at `256`.

Training repeatedly counts adjacent token-pair frequencies and merges exactly one pair per round, preferring higher frequency and breaking ties by the lexicographically smaller pair. This tie-break makes training fully deterministic: the same corpus always yields the same merge sequence. Encoding replays the learned merges in rank order; decoding concatenates each id's byte chunk and decodes the stream as UTF-8.

## How the model works

**Sinusoidal position encoding** — fixed `sin`/`cos` encodings from the original Transformer paper, added to token embeddings so the model has a sense of order without learned position parameters.

**Causal self-attention** — a single fused `qkv_proj` produces queries, keys, and values, which are split into `n_heads` heads. Attention scores are scaled by `1/√head_dim`, masked with an upper-triangular mask so position `t` can only attend to positions `≤ t`, softmax-normalized, dropout-applied, and used to combine values. Heads are merged back and run through an output projection. The mask guarantees changing a future token never alters logits at earlier positions.

**Pre-LN blocks** — each block is two residual updates: `x = x + attn(ln1(x))` then `x = x + ff(ln2(x))`. Pre-layernorm keeps gradients stable in deeper stacks.

**Generation** — `generate()` extends a prompt one token at a time, cropping context to `max_seq_len`, supporting greedy decoding (`temperature ≤ 0` or `top_k == 1`) and temperature + top-k sampling.

## Training

The loss is next-token cross-entropy computed directly from logits via `logsumexp` minus the gathered target logit, which is numerically stable and works for any number of leading batch dimensions. Batches are sampled as random length-`seq_len` windows from a 1D token stream, with targets shifted one position right.

Default config: 4 layers, 8 heads, `d_model=384`, `d_ff=1536`, seq len 128, vocab 1024, Adam at `3e-4`, 1200 steps, 90/10 train/val split.

```bash
pip install torch
# Place data/tinystories_subset.txt, then:
python -m transformer_lm.run_train
```

This writes `transformer_lm/artifacts/tokenizer.json` and `transformer_lm/artifacts/checkpoint.pt`.

## Results

| Metric | Value |
|--------|-------|
| Validation loss | ~3.04 |
| Public-tail perplexity | below 100 |

Sanity-check perplexity against held-out text:

```bash
python -m transformer_lm.check_perplexity
```

Generate text from a trained checkpoint:

```bash
python -m transformer_lm.serve \
  --checkpoint transformer_lm/artifacts/checkpoint.pt \
  --tokenizer transformer_lm/artifacts/tokenizer.json \
  --prompt "Once upon a time" \
  --max-new-tokens 80 --temperature 0.7 --top-k 20
```

## Tests

```bash
pip install torch pytest
pytest -q
```

The tests check that the tokenizer round-trips any UTF-8 text and trains deterministically, that changing a future token never changes earlier logits (the causal mask works), that the hand-written loss matches `F.cross_entropy`, that generation is reproducible and runs past the context length, that a tiny model can overfit a short sequence, and that checkpoints save and load exactly. They run automatically on every push and pull request.

## Repo structure

```
transformer_lm/
├── tokenizer.py          # byte-level BPE: train / encode / decode / save / load
├── model.py              # TransformerConfig, CausalSelfAttention, TransformerBlock,
│                         #   TransformerLM, sinusoidal_position_encoding, generate
├── train.py              # cross_entropy_from_logits, get_batch, train_step,
│                         #   evaluate, save/load_checkpoint
├── run_train.py          # end-to-end training script with live progress bars
├── serve.py              # CLI text generation from a checkpoint
├── check_perplexity.py   # local perplexity sanity check
└── artifacts/
    └── tokenizer.json    # learned merges (checkpoint regenerated via run_train)
tests/
├── test_tokenizer.py     # round-trip, determinism, save/load
└── test_model.py         # causal mask, loss, generation, overfit, checkpoints
```

## Notes

The trained `checkpoint.pt` (~90MB) is gitignored to keep the repo light — regenerate it with `python -m transformer_lm.run_train`. The `data/` corpus is also gitignored.

Python 3.10+, PyTorch.
