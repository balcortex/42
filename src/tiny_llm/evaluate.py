"""Held-out perplexity evaluation."""

from __future__ import annotations

import math

import numpy as np
import torch

from tiny_llm.data import PackedTokenDataset
from tiny_llm.model import TinyLLM


@torch.no_grad()
def perplexity(
    model: TinyLLM,
    tokens: np.ndarray,
    seq_len: int = 512,
    batch_size: int = 8,
    device: torch.device | None = None,
    max_batches: int | None = None,
) -> float:
    """Mean next-token loss over packed windows; returns exp(loss)."""
    device = device or next(model.parameters()).device
    model.eval()
    ds = PackedTokenDataset(tokens, seq_len)
    total_loss, count = 0.0, 0
    for i in range(0, len(ds), batch_size):
        if max_batches is not None and count >= max_batches:
            break
        batch = torch.stack([ds[j] for j in range(i, min(i + batch_size, len(ds)))])
        total_loss += model.loss(batch.to(device)).item()
        count += 1
    return math.exp(total_loss / max(count, 1))
