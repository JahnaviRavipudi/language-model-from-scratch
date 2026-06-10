from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .model import TransformerConfig


def cross_entropy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

    # logsumexp over vocab dimension (last dim)
    log_normalizer = torch.logsumexp(logits, dim=-1)

    # Gather the logit of the correct class at each position
    target_logits = torch.gather(logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    # Per-position loss
    per_position_loss = log_normalizer - target_logits

    # Average over all positions
    return per_position_loss.mean()


def get_batch(
    token_ids: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    # We need windows of length seq_len+1 to get x and y
    max_start = len(token_ids) - seq_len - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))

    x = torch.stack([token_ids[s : s + seq_len] for s in starts])
    y = torch.stack([token_ids[s + 1 : s + 1 + seq_len] for s in starts])

    return x.to(device), y.to(device)


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    
    model.train()
    optimizer.zero_grad()

    logits = model(x)
    loss = cross_entropy_from_logits(logits, y)

    loss.backward()
    optimizer.step()

    return loss.item()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
) -> float:
    
    model.eval()
    device = str(next(model.parameters()).device)

    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(val_tokens, batch_size=batch_size, seq_len=seq_len, device=device)
        logits = model(x)
        losses.append(float(cross_entropy_from_logits(logits, y).item()))
    return sum(losses) / len(losses)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: TransformerConfig,
) -> None:
    
    payload: dict[str, Any] = {
        "step": step,
        "config": asdict(config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return {"step": payload.get("step", 0), "config": payload.get("config", {})}
