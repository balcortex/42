import pytest
from PIL import Image

from dashboard.media import render_architecture, render_forward_pass, render_loss_curve


def _metrics():
    return [
        {"type": "step", "step": 5, "loss": 9.68},
        {"type": "step", "step": 10, "loss": 8.20},
        {"type": "step", "step": 15, "loss": 7.56},
        {"type": "val", "step": 15, "perplexity": 3700.0},
    ]


def test_loss_curve_renders_png(tmp_path):
    out = render_loss_curve(_metrics(), tmp_path / "loss.png")
    assert out.exists() and out.stat().st_size > 0
    with Image.open(out) as img:
        assert img.size == (1280, 720)


def test_diagrams_render(tmp_path):
    for fn, name in [(render_architecture, "arch.png"), (render_forward_pass, "fwd.png")]:
        out = fn(tmp_path / name)
        assert out.exists() and out.stat().st_size > 0
