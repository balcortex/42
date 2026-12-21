import math

import pytest

from tiny_llm.teach import (
    lr_schedule_points, make_demo_model, one_training_step, random_batch, vram_estimate,
)


def test_lr_schedule_warmup_then_decay():
    pts = lr_schedule_points(max_steps=100, warmup_steps=10, learning_rate=1e-3, min_lr_ratio=0.1)
    assert pts[0]["lr"] < pts[5]["lr"] <= 1e-3
    assert pts[-1]["lr"] < pts[10]["lr"]


def test_vram_estimate_sums_components():
    est = vram_estimate(304_000_000, 2, 1024, 32768)
    assert est["total_gb"] > est["weights_gb"]
    assert est["fits_16gb"] is True
    assert vram_estimate(5_000_000_000, 8, 4096, 128_000)["fits_16gb"] is False


def test_one_training_step_reduces_or_changes_loss():
    model = make_demo_model()
    batch = random_batch(model.cfg.vocab_size, batch=4, seq_len=32, seed=42)
    result = one_training_step(model, batch, lr=0.01)
    assert math.isfinite(result["loss_before"])
    assert math.isfinite(result["loss_after"])
    assert result["loss_after"] != result["loss_before"]
