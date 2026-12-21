"""Generate text from a checkpoint. Usage:
python scripts/generate.py runs/smoke/ckpt_20.pt "Hello" --max-new 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_llm.config import ModelConfig  # noqa: E402
from tiny_llm.generate import generate  # noqa: E402
from tiny_llm.model import TinyLLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("prompt", nargs="?", default="Hello")
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = TinyLLM(cfg)
    model.load_state_dict(ckpt["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # Tokenize by byte values (smoke-test fallback; use a real tokenizer for real runs).
    prompt_ids = torch.tensor([[ord(c) % cfg.vocab_size for c in args.prompt]], dtype=torch.long)
    out = generate(model, prompt_ids, max_new_tokens=args.max_new, temperature=args.temperature, device=device)
    print("".join(chr(int(t)) if 32 <= int(t) < 127 else "?" for t in out[0].tolist()))


if __name__ == "__main__":
    main()
