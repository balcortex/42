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

## Data

```powershell
.\.venv\Scripts\python.exe scripts\build_data.py            # 100k English + 50k code docs, vocab 32768
.\.venv\Scripts\python.exe scripts\build_data.py --small     # quick smoke version
```

Sources (streamed, no gating): `HuggingFaceFW/fineweb-edu` (sample-10BT) and
`codeparrot/codeparrot-clean` (Python). Output: `data/tokenizer.json`,
`data/train.npy` (247M tokens), `data/val.npy` (2.2M tokens).

## Main run

```powershell
.\.venv\Scripts\python.exe scripts\train.py configs\train_real.yaml
.\.venv\Scripts\python.exe scripts\generate.py runs\main\ckpt_2000.pt "The capital of France is"
```

## Dashboard

```powershell
.\.venv\Scripts\python.exe scripts\dashboard.py
```

Then open http://127.0.0.1:5000 (binds to localhost only). Tabs:

- **Runs & Metrics** — GPU/system cards, run table, loss chart (from `runs/*/metrics.jsonl`)
- **Playground** — generate from any checkpoint with temperature / top-k / top-p
- **Next-token Probe** — top-k predictions after a prompt
- **Tokenizer** — encode/decode inspection
- **Eval** — held-out perplexity on `data/val.npy`
- **Learn** — real attention heatmaps, step-by-step generation, one-training-step demo,
  LR schedule chart, VRAM calculator
- **Media** — diagrams and videos (Pillow + ffmpeg) generated from live run data;
  output lands in `media/` (git-ignored)

## Roadmap

1. ✅ Env check + smoke test (~20M params, synthetic data)
2. ✅ 32k BPE tokenizer on English + code; packed `.npy` train/val files
3. ✅ Real-data sanity run (304M, loss 9.7 → 7.5 in 40 steps)
4. ✅ Local dashboard (runs, metrics, playground, probe, tokenizer, eval)
5. Long main run (~2000+ steps), then scale to ~450M / seq 2048 if VRAM allows

Checkpoints and datasets are kept out of Git (see `.gitignore`).
