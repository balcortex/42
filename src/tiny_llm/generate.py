"""Autoregressive text generation with optional sampling."""

from __future__ import annotations

import torch

from tiny_llm.model import TinyLLM


@torch.no_grad()
def generate(
    model: TinyLLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample tokens one at a time. prompt_ids: (B, T). Returns (B, T + new)."""
    device = device or next(model.parameters()).device
    model.eval()
    idx = prompt_ids.to(device)
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :]
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            if top_k is not None:
                values, indices = torch.topk(probs, top_k)
                probs = torch.zeros_like(probs).scatter_(1, indices, values)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            if top_p is not None and top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = sorted_probs.cumsum(dim=-1)
                mask = cumulative - sorted_probs > top_p
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            nxt = torch.multinomial(probs, num_samples=1)
        else:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        if eos_token_id is not None and (nxt == eos_token_id).all():
            break
    return idx
