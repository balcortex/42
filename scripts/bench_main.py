"""Benchmark the 304M model: peak VRAM and tokens/sec for a few micro-batch sizes."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_llm.config import ModelConfig
from tiny_llm.model import TinyLLM

cfg = ModelConfig.from_yaml("configs/model_main.yaml")
model = TinyLLM(cfg).cuda()
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=6e-4, fused=True)

for bs in [1, 2, 4]:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    idx = torch.randint(0, cfg.vocab_size, (bs, 1024), device="cuda")
    try:
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(idx)
        loss.backward()
        torch.cuda.synchronize()
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"bs={bs} seq=1024  {dt:.2f}s  peak {peak:.2f} GB  {bs*1024/dt:,.0f} tok/s (fwd+bwd)")
        opt.zero_grad(set_to_none=True)
    except RuntimeError as e:
        print(f"bs={bs} OOM: {str(e)[:120]}")
        break
