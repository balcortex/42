"""Training loop: BF16 autocast, fused AdamW, warmup + cosine LR, checkpointing."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from tiny_llm.config import TrainConfig
from tiny_llm.data import PackedTokenDataset, make_synthetic_tokens
from tiny_llm.evaluate import perplexity
from tiny_llm.model import TinyLLM


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.learning_rate * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def save_checkpoint(model: torch.nn.Module, path: str | Path, step: int, loss: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "step": step, "loss": loss, "config": model.cfg.to_dict()},
        path,
    )


def load_checkpoint(model: torch.nn.Module, path: str | Path, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    return ckpt


def train(cfg: TrainConfig, device: torch.device | None = None) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = TinyLLM(cfg.model_config).to(device)
    # NOTE: gradient checkpointing is not yet implemented for these blocks;
    # enable it once Block.forward uses torch.utils.checkpoint.
    if cfg.gradient_checkpointing:
        print("Warning: gradient_checkpointing requested but not implemented; continuing without it.")

    if cfg.data_path:
        tokens = np.load(cfg.data_path)
    else:
        print("No data_path set — using synthetic tokens for a smoke run.")
        tokens = make_synthetic_tokens(vocab_size=cfg.model_config.vocab_size, n=200_000, seed=cfg.seed)

    ds = PackedTokenDataset(tokens, cfg.seq_len)
    loader = DataLoader(
        ds, batch_size=cfg.micro_batch_size, shuffle=True, num_workers=0, drop_last=True
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=cfg.betas,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    use_bf16 = cfg.bf16 and device.type == "cuda"
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"model": cfg.model_config.to_dict()}, indent=2))
    metrics_path = out / "metrics.jsonl"
    metrics_path.write_text("")  # fresh log for this run

    def log_metric(**fields) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(fields) + "\n")

    step, accum = 0, 0
    t0 = time.time()
    running_loss = 0.0
    last_loss = 0.0
    model.train()
    for batch in loader:
        if step >= cfg.max_steps:
            break
        batch = batch.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model.loss(batch) / cfg.grad_accum_steps
        loss.backward()
        running_loss += loss.item()
        accum += 1
        if accum == cfg.grad_accum_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, cfg)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            accum = 0
            if step % cfg.log_every == 0:
                last_loss = running_loss / cfg.log_every
                log_metric(
                    type="step",
                    step=step,
                    loss=last_loss,
                    lr=opt.param_groups[0]["lr"],
                    elapsed_s=time.time() - t0,
                    tokens_per_sec=(step * cfg.micro_batch_size * cfg.grad_accum_steps
                                    * cfg.seq_len / max(time.time() - t0, 1e-9)),
                    peak_vram_gb=(torch.cuda.max_memory_allocated() / 1e9
                                  if device.type == "cuda" else 0.0),
                )
                print(
                    f"step {step:>5}/{cfg.max_steps}  loss {last_loss:.4f}  "
                    f"lr {opt.param_groups[0]['lr']:.2e}  {time.time() - t0:.1f}s"
                )
                running_loss = 0.0
            if cfg.eval_every and cfg.val_path and step % cfg.eval_every == 0:
                ppl = perplexity(model, np.load(cfg.val_path), seq_len=cfg.seq_len,
                                 batch_size=cfg.micro_batch_size, device=device,
                                 max_batches=32)
                log_metric(type="val", step=step, perplexity=ppl)
                print(f"  val perplexity @ step {step}: {ppl:.2f}")
            if step % cfg.save_every == 0 or step == cfg.max_steps:
                save_checkpoint(model, out / f"ckpt_{step}.pt", step, last_loss)
                print(f"  saved {out / f'ckpt_{step}.pt'}")

    return {"steps": step, "final_loss": last_loss}
