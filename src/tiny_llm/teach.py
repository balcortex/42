"""Teaching helpers: inspectable forward passes and single-step demos.

These are intentionally *slow and explicit* versions of the real operations,
used by the dashboard to show *how* training works. They do not affect the
production training path.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F

from tiny_llm.config import ModelConfig
from tiny_llm.model import TinyLLM, build_rope_cache, apply_rope
from tiny_llm.train import lr_at


def _token_text(tokenizer, token_id: int) -> str:
    text = tokenizer.id_to_token(token_id) or ""
    return text.replace("Ġ", " ").replace("Ċ", "\n")


def attention_heatmap(
    model: TinyLLM, prompt_ids: list[int], layer: int = 0, head: int = 0, device: torch.device | None = None
) -> dict:
    """Return per-head attention weights for the given prompt (layer, head)."""
    device = device or next(model.parameters()).device
    model.eval()
    block = model.blocks[layer]
    cos, sin = model._get_rope(len(prompt_ids), device)
    x = model.token_emb(torch.tensor([prompt_ids], device=device))
    for i in range(layer):
        x = model.blocks[i](x, cos, sin)

    attn = block.attn
    h = block.attn_norm(x)
    q = attn.q_proj(h).view(1, -1, attn.n_head, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(h).view(1, -1, attn.n_kv_head, attn.head_dim).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    rep = attn.n_head // attn.n_kv_head
    k = k.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q[0, head], k[0, head].transpose(0, 1)) / math.sqrt(attn.head_dim)
    T = scores.shape[0]
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    scores = torch.softmax(scores, dim=-1)
    return {
        "layer": layer,
        "head": head,
        "n_heads": attn.n_head,
        "tokens": prompt_ids,
        "weights": [[round(float(v), 4) for v in row] for row in scores.tolist()],
    }


def generate_step_by_step(
    model: TinyLLM,
    prompt_ids: list[int],
    max_new: int = 10,
    temperature: float = 0.8,
    top_k: int = 5,
    eos_token_id: int | None = None,
    device: torch.device | None = None,
) -> list[dict]:
    """Generate token-by-token, recording the top-k candidates at each step."""
    device = device or next(model.parameters()).device
    model.eval()
    idx = torch.tensor([prompt_ids], device=device)
    steps: list[dict] = []
    for _ in range(max_new):
        with torch.no_grad():
            logits = model(idx)[:, -1, :]
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            values, indices = torch.topk(probs, k=top_k)
            nxt = torch.multinomial(probs, num_samples=1)
        steps.append({
            "step": len(steps),
            "context": idx[0].tolist(),
            "top": [{"id": int(i), "prob": round(float(v), 6)} for i, v in zip(indices[0].tolist(), values[0].tolist())],
            "chosen_id": int(nxt.item()),
        })
        idx = torch.cat([idx, nxt], dim=1)
        if eos_token_id is not None and int(nxt.item()) == eos_token_id:
            break
    return steps


def one_training_step(
    model: TinyLLM,
    batch_ids: torch.Tensor,
    lr: float,
    device: torch.device | None = None,
) -> dict:
    """One forward + backward + optimizer step on a random batch; report before/after loss."""
    device = device or next(model.parameters()).device
    model.to(device)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    with torch.no_grad():
        loss_before = model.loss(batch_ids.to(device)).item()
    loss = model.loss(batch_ids.to(device))
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        loss_after = model.loss(batch_ids.to(device)).item()
    return {"loss_before": loss_before, "loss_after": loss_after, "lr": lr}


def make_demo_model(vocab_size: int = 256, n_layer: int = 2, n_embd: int = 32) -> TinyLLM:
    """Tiny model used for the 'one step' demo (fast on CPU/GPU)."""
    cfg = ModelConfig(
        vocab_size=vocab_size, n_layer=n_layer, n_embd=n_embd,
        n_head=4, n_kv_head=2, intermediate_size=64, max_seq_len=64,
    )
    return TinyLLM(cfg)


def lr_schedule_points(
    max_steps: int = 1000, warmup_steps: int = 100, learning_rate: float = 6e-4, min_lr_ratio: float = 0.1
) -> list[dict]:
    """Sample the warmup+cosine LR schedule used by the trainer."""
    cfg = type("Cfg", (), {"max_steps": max_steps, "warmup_steps": warmup_steps,
                           "learning_rate": learning_rate, "min_lr_ratio": min_lr_ratio})()
    return [{"step": s, "lr": lr_at(s, cfg)} for s in range(0, max_steps + 1, max(1, max_steps // 200))]


def vram_estimate(n_params: int, micro_batch: int, seq_len: int, vocab_size: int, grad_accum: int = 1) -> dict:
    """Rough VRAM budget: weights + grads + Adam states + activations/logits."""
    weights_gb = n_params * 2 / 1e9
    grads_gb = n_params * 2 / 1e9
    adam_gb = n_params * 8 / 1e9  # fp32 moments
    logits_gb = micro_batch * seq_len * vocab_size * 4 / 1e9  # fp32 logits
    activations_gb = micro_batch * seq_len * 1024 * 2 / 1e9  # rough hidden-state estimate
    total = weights_gb + grads_gb + adam_gb + logits_gb + activations_gb
    return {
        "weights_gb": round(weights_gb, 3),
        "grads_gb": round(grads_gb, 3),
        "optimizer_gb": round(adam_gb, 3),
        "logits_gb": round(logits_gb, 3),
        "activations_gb": round(activations_gb, 3),
        "total_gb": round(total, 3),
        "fits_16gb": total < 16.0,
    }


def random_batch(vocab_size: int, batch: int = 4, seq_len: int = 32, seed: int = 42) -> torch.Tensor:
    rng = random.Random(seed)
    return torch.tensor([[rng.randrange(vocab_size) for _ in range(seq_len + 1)] for _ in range(batch)])
