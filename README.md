# 42 — train a tiny LLM from scratch

Goal: a ~300M-parameter decoder-only LLM (BF16 weights ≈ 0.6 GB), trained from
scratch on English + code on a single **RTX 5060 Ti 16 GB**. Stretch target: ~450M
params (≈ 0.9 GB).

## Architecture

Llama-style transformer: RoPE, RMSNorm, SwiGLU, grouped-query attention (GQA),
tied embeddings, PyTorch SDPA (no FlashAttention needed on Windows).

| Preset | Params | Config |
|---|---|---|
| small (smoke test) | ~20M | `configs/model_small.yaml` |
| main | ~300M | `configs/model_main.yaml` |
| large | ~450M | `configs/model_large.yaml` |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev]
.\.venv\Scripts\python.exe scripts\check_env.py
```

The `cu128` build is required for Blackwell (`sm_120`) GPUs.

## Smoke test

```powershell
.\.venv\Scripts\python.exe scripts\train.py configs\train_smoke.yaml
.\.venv\Scripts\python.exe scripts\generate.py runs\smoke\ckpt_20.pt "Hello" --max-new 64
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Roadmap

1. ✅ Env check + smoke test (~20M params, synthetic data)
2. Train a 32k BPE tokenizer on English + code samples
3. Stream + tokenize real datasets (FineWeb-Edu / code), pack into `.npy` token files
4. Main run (~300M), then scale to ~450M / seq 2048 if VRAM allows

Checkpoints and datasets are kept out of Git (see `.gitignore`).
