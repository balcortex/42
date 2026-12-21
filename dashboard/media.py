"""Generate educational media assets (PNG diagrams + MP4 videos) from live data.

All rendering is Pillow + ffmpeg (no matplotlib / moviepy). Videos are produced
as a sequence of PNG frames encoded with ffmpeg.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

MEDIA_DIR = Path(__file__).resolve().parents[1] / "media"

BG = (13, 17, 23)
CARD = (22, 27, 34)
BORDER = (48, 54, 61)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
ORANGE = (210, 153, 34)


def _font(size: int = 24, bold: bool = False):
    for name in ("arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _canvas(w: int = 1280, h: int = 720, title: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    if title:
        d.text((48, 32), title, fill=TEXT, font=_font(36, bold=True))
        d.line([(48, 84), (w - 48, 84)], fill=BORDER, width=2)
    return img, d


def _card(d: ImageDraw.ImageDraw, box, title: str, body: str) -> None:
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=10, fill=CARD, outline=BORDER, width=2)
    d.text((x0 + 20, y0 + 16), title, fill=TEXT, font=_font(22, bold=True))
    d.multiline_text((x0 + 20, y0 + 56), body, fill=MUTED, font=_font(18), spacing=6)


def render_loss_curve(metrics: list[dict], out: Path, title: str = "Loss over training") -> Path:
    """Render a static loss-curve PNG from metrics.jsonl rows."""
    img, d = _canvas(title=title)
    pts = [m for m in metrics if m.get("type") == "step" and m.get("loss") is not None]
    if not pts:
        d.text((48, 140), "No step metrics yet — run a training job first.", fill=MUTED, font=_font(24))
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        return out
    xs = [p["step"] for p in pts]
    ys = [p["loss"] for p in pts]
    pad = 90
    plot = (pad, 130, 1280 - pad, 720 - 90)
    x0, y0, x1, y1 = plot
    min_x, max_x = min(xs), max(xs) or 1
    min_y, max_y = min(ys), max(ys)
    span_y = max(max_y - min_y, 1e-9)

    def X(v):
        return x0 + (v - min_x) / max(max_x - min_x, 1) * (x1 - x0)

    def Y(v):
        return y1 - (v - min_y) / span_y * (y1 - y0)

    d.rectangle(plot, outline=BORDER, width=2)
    d.line([(X(p["step"]), Y(p["loss"])) for p in pts], fill=BLUE, width=4)
    for p in pts:
        d.ellipse([X(p["step"]) - 5, Y(p["loss"]) - 5, X(p["step"]) + 5, Y(p["loss"]) + 5], fill=BLUE)
    d.text((x0, y1 + 16), f"step {min_x}", fill=MUTED, font=_font(18))
    d.text((x1 - 90, y1 + 16), f"step {max_x}", fill=MUTED, font=_font(18))
    d.text((x0, y0 - 34), f"loss {max_y:.3f}", fill=MUTED, font=_font(18))
    d.text((x0, y1 - 10), f"loss {min_y:.3f}", fill=MUTED, font=_font(18))
    d.text((48, 660), f"first loss {ys[0]:.4f}  →  last loss {ys[-1]:.4f}  ({len(pts)} logged steps)",
           fill=GREEN, font=_font(22, bold=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_architecture(out: Path) -> Path:
    """Render a transformer block diagram."""
    img, d = _canvas(title="Transformer block — what happens to one token")
    blocks = [
        ("Token embedding", "Token id → vector of n_embd numbers.\nSame table used as the output head (tied)."),
        ("RMSNorm", "Rescale each vector so its RMS is 1.\nKeeps activations stable."),
        ("Attention (GQA)", "Each token looks at previous tokens.\nRoPE encodes position. KV heads are shared."),
        ("Residual add", "x = x + attention_output.\nThe original signal is never lost."),
        ("SwiGLU FFN", "Expand → gate → shrink.\nWhere most of the parameters live."),
        ("LM head", "Project back to vocab_size logits.\nSoftmax → next-token probabilities."),
    ]
    x, y, w, h = 48, 120, 1184, 88
    for i, (title, body) in enumerate(blocks):
        _card(d, (x, y, x + w, y + h), f"{i + 1}. {title}", body)
        if i < len(blocks) - 1:
            d.text((x + w // 2 - 8, y + h), "↓", fill=BLUE, font=_font(28, bold=True))
        y += h + 34
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_forward_pass(out: Path) -> Path:
    """Render a one-token forward-pass walkthrough."""
    img, d = _canvas(title="One forward pass — predicting the next token")
    steps = [
        ("1. Prompt", "Text is split into token ids by the BPE tokenizer."),
        ("2. Embed", "Each id becomes a vector (token embedding)."),
        ("3. Layers", "24 transformer blocks refine the vectors (attention + MLP)."),
        ("4. Logits", "Final vector → scores for every token in the 32k vocabulary."),
        ("5. Sample", "Softmax + temperature/top-k picks the next token, then repeat."),
    ]
    y = 120
    for title, body in steps:
        _card(d, (48, y, 1232, y + 92), title, body)
        y += 118
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def _encode_video(frames: list[Path], out: Path, fps: int = 10) -> Path:
    """Encode a list of PNG frames (already in a shared dir) into an MP4 with ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed; cannot encode videos.")
    if not frames:
        raise ValueError("no frames to encode")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(frames[0].parent / "frame_%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    shutil.rmtree(frames[0].parent, ignore_errors=True)
    return out


def make_loss_video(metrics: list[dict], out: Path, fps: int = 10) -> Path:
    """Animate the loss curve being drawn, one frame per logged step."""
    pts = [m for m in metrics if m.get("type") == "step" and m.get("loss") is not None]
    if len(pts) < 2:
        raise ValueError("need at least 2 logged steps to make a loss video")
    tmp = out.parent / f".frames_{out.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(1, len(pts) + 1):
        frame = tmp / f"frame_{i - 1:04d}.png"
        render_loss_curve(pts[:i], frame, title=f"Loss over training — step {pts[i - 1]['step']}")
        frames.append(frame)
    return _encode_video(frames, out, fps=fps)


def make_architecture_video(out: Path, fps: int = 2) -> Path:
    """Show each transformer stage appearing one at a time."""
    stages = [
        ("Token embedding", "Token id → vector"),
        ("RMSNorm", "Rescale the vector"),
        ("Attention", "Look at previous tokens"),
        ("Residual", "Keep the original signal"),
        ("SwiGLU FFN", "Expand, gate, shrink"),
        ("LM head", "Score every token"),
    ]
    tmp = out.parent / f".frames_{out.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(1, len(stages) + 1):
        img, d = _canvas(title="Transformer block — stages")
        y = 120
        for title, body in stages[:i]:
            _card(d, (48, y, 1232, y + 92), title, body)
            y += 118
        frame = tmp / f"frame_{i - 1:04d}.png"
        img.save(frame)
        frames.append(frame)
    return _encode_video(frames, out, fps=fps)
