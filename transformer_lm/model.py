from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TransformerConfig:
    vocab_size: int
    max_seq_len: int
    n_layers: int
    n_heads: int
    d_model: int
    d_ff: int
    dropout: float


def sinusoidal_position_encoding(
    seq_len: int,
    d_model: int,
) -> torch.Tensor:
    
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)  # [T, 1]
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )  # [d_model/2]

    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    return pe.unsqueeze(0)  # [1, T, d_model]


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.d_model // config.n_heads

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # [B, T, 3*d_model]
        q, k, v = qkv.split(self.d_model, dim=2)  # each [B, T, d_model]

        # Reshape to [B, n_heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, n_heads, T, T]

        # Causal mask: block future positions
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # Normalize and apply dropout
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Combine values
        out = torch.matmul(attn_weights, v)  # [B, n_heads, T, head_dim]

        # Merge heads back
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # Output projection + residual dropout
        out = self.resid_dropout(self.out_proj(out))
        return out


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention with residual
        x = x + self.attn(self.ln1(x))
        # Pre-norm feed-forward with residual
        x = x + self.ff(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape

        if T > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
            )

        # Token embeddings + sinusoidal positional encoding
        tok_emb = self.token_emb(input_ids)  # [B, T, d_model]
        pos_enc = sinusoidal_position_encoding(T, self.config.d_model).to(
            device=input_ids.device, dtype=tok_emb.dtype
        )
        x = self.drop(tok_emb + pos_enc)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm + projection to vocab
        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B, T, vocab_size]
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
       
        for _ in range(max_new_tokens):
            # Crop context to max_seq_len if needed
            context = input_ids[:, -self.config.max_seq_len:]

            # Forward pass
            logits = self.forward(context)

            # Only use the last position's logits
            logits_last = logits[:, -1, :]  # [B, vocab_size]

            # Greedy decoding
            if temperature <= 0 or (top_k is not None and top_k == 1):
                next_token = logits_last.argmax(dim=-1, keepdim=True)  # [B, 1]
            else:
                # Temperature scaling
                logits_last = logits_last / temperature

                # Top-k filtering
                if top_k is not None:
                    topk_vals, _ = torch.topk(logits_last, top_k, dim=-1)
                    threshold = topk_vals[:, -1].unsqueeze(-1)
                    logits_last = logits_last.masked_fill(
                        logits_last < threshold, float('-inf')
                    )

                probs = torch.softmax(logits_last, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]

            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids
