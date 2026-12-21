"""Model shape and forward/backward tests (CPU-safe)."""

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.model import TinyLLM, build_rope_cache


def _tiny_cfg(**kwargs) -> ModelConfig:
    base = dict(vocab_size=64, n_layer=2, n_embd=32, n_head=4, n_kv_head=2, intermediate_size=64, max_seq_len=32)
    base.update(kwargs)
    return ModelConfig(**base)


def test_forward_shape_and_loss():
    model = TinyLLM(_tiny_cfg())
    idx = torch.randint(0, 64, (2, 16))
    logits = model(idx)
    assert logits.shape == (2, 16, 64)
    loss = model.loss(idx)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()


def test_tied_embeddings_share_weight():
    model = TinyLLM(_tiny_cfg(tie_embeddings=True))
    assert model.lm_head.weight is model.token_emb.weight


def test_gqa_attention_runs():
    model = TinyLLM(_tiny_cfg(n_head=8, n_kv_head=2, n_embd=32))
    assert model(torch.randint(0, 64, (1, 8))).shape == (1, 8, 64)


def test_rope_cache_shapes():
    cos, sin = build_rope_cache(16, 32, torch.device("cpu"))
    assert cos.shape == (16, 32)
    assert sin.shape == (16, 32)


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=64, n_embd=32, n_head=3)
