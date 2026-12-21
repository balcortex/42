r"""Local-only Flask dashboard for the tiny LLM project.

Run:  .\.venv\Scripts\python.exe scripts\dashboard.py
Then open http://127.0.0.1:5000

The server binds to 127.0.0.1 only and loads checkpoints on demand.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, request

from dashboard.state import DATA_DIR, RUNS_DIR, DashboardState

app = Flask(__name__)
state = DashboardState()

CKPT_RE = re.compile(r"ckpt_(\d+)\.pt$")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except OSError:
        pass
    return rows


def _summarize_run(run_dir: Path) -> dict:
    metrics = _read_jsonl(run_dir / "metrics.jsonl")
    steps = [m for m in metrics if m.get("type") == "step"]
    vals = [m for m in metrics if m.get("type") == "val"]
    ckpts = []
    for p in sorted(run_dir.glob("ckpt_*.pt")):
        m = CKPT_RE.search(p.name)
        ckpts.append({
            "name": p.name,
            "path": str(p),
            "step": int(m.group(1)) if m else None,
            "size_mb": round(p.stat().st_size / 1e6, 1),
            "mtime": p.stat().st_mtime,
        })
    config = {}
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {
        "name": run_dir.name,
        "path": str(run_dir),
        "config": config,
        "checkpoints": ckpts,
        "metrics": {
            "steps_logged": len(steps),
            "first_loss": steps[0].get("loss") if steps else None,
            "last_loss": steps[-1].get("loss") if steps else None,
            "last_step": steps[-1].get("step") if steps else None,
            "last_lr": steps[-1].get("lr") if steps else None,
            "last_tokens_per_sec": steps[-1].get("tokens_per_sec") if steps else None,
            "peak_vram_gb": max((s.get("peak_vram_gb", 0) for s in steps), default=0.0),
            "last_perplexity": vals[-1].get("perplexity") if vals else None,
        },
    }


def _resolve_checkpoint(name: str) -> Path | None:
    """Resolve a checkpoint by run/checkpoint name, confined to RUNS_DIR."""
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    for run_dir in RUNS_DIR.iterdir() if RUNS_DIR.exists() else []:
        if not run_dir.is_dir():
            continue
        candidate = run_dir / name
        if candidate.is_file() and candidate.suffix == ".pt":
            return candidate.resolve()
    return None


def _gpu_info() -> dict:
    info: dict = {"cuda": torch.cuda.is_available()}
    if not info["cuda"]:
        return info
    try:
        props = torch.cuda.get_device_properties(0)
        info.update({
            "name": props.name,
            "total_vram_gb": round(props.total_memory / 1e9, 2),
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        })
    except Exception as exc:  # pragma: no cover - defensive
        info["error"] = str(exc)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            temp, power, util, mem_used = (p.strip() for p in out.stdout.strip().split(","))
            info.update({
                "temperature_c": float(temp), "power_w": float(power),
                "utilization_pct": float(util), "used_vram_mb": float(mem_used),
            })
    except Exception:
        pass
    return info


@app.get("/")
def index() -> str:
    return (Path(__file__).parent / "templates" / "index.html").read_text(encoding="utf-8")


@app.get("/api/runs")
def api_runs():
    runs = [_summarize_run(d) for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if d.is_dir()] if RUNS_DIR.exists() else []
    return jsonify({"runs": runs, "loaded_checkpoint": state.model_path})


@app.get("/api/runs/<name>/metrics")
def api_run_metrics(name: str):
    run_dir = RUNS_DIR / name
    if not run_dir.is_dir() or ".." in name or "/" in name or "\\" in name:
        return jsonify({"error": "run not found"}), 404
    return jsonify({"name": name, "metrics": _read_jsonl(run_dir / "metrics.jsonl")})


@app.get("/api/system")
def api_system():
    data = {}
    for name in ("train.npy", "val.npy", "tokenizer.json", "tokenizer_train.txt"):
        p = DATA_DIR / name
        if p.exists():
            data[name] = {"size_mb": round(p.stat().st_size / 1e6, 1)}
    return jsonify({"gpu": _gpu_info(), "data": data, "torch": torch.__version__})


def _require_model(checkpoint: str) -> tuple[bool, str | None]:
    path = _resolve_checkpoint(checkpoint)
    if path is None:
        return False, None
    state.load(path)
    if state.tokenizer is None:
        return False, None
    return True, str(path)


@app.post("/api/generate")
def api_generate():
    body = request.get_json(silent=True) or {}
    checkpoint = body.get("checkpoint", "")
    prompt = body.get("prompt", "")
    if not checkpoint or not prompt:
        return jsonify({"error": "checkpoint and prompt are required"}), 400
    ok, _ = _require_model(checkpoint)
    if not ok:
        return jsonify({"error": "checkpoint not found or tokenizer missing"}), 404
    try:
        from tiny_llm.generate import generate
        from tiny_llm.tokenizer import decode_ids

        max_new = max(1, min(int(body.get("max_new_tokens", 64)), 512))
        temperature = max(0.0, min(float(body.get("temperature", 0.8)), 2.0))
        top_k = body.get("top_k") or None
        top_p = body.get("top_p") or None
        prompt_ids = torch.tensor([state.tokenizer.encode(prompt).ids], dtype=torch.long)
        t0 = time.time()
        with state.lock:
            out = generate(
                state.model, prompt_ids, max_new_tokens=max_new,
                temperature=temperature,
                top_k=int(top_k) if top_k else None,
                top_p=float(top_p) if top_p else None,
                eos_token_id=state.tokenizer.token_to_id("< |endoftext|>"),
                device=state.device,
            )
        return jsonify({
            "text": decode_ids(state.tokenizer, out[0].tolist()),
            "prompt_tokens": len(prompt_ids[0]),
            "generated_tokens": int(out.shape[1] - prompt_ids.shape[1]),
            "elapsed_s": round(time.time() - t0, 3),
            "checkpoint": checkpoint,
        })
    except Exception as exc:
        return jsonify({"error": f"generation failed: {exc}"}), 500


@app.post("/api/probe")
def api_probe():
    body = request.get_json(silent=True) or {}
    checkpoint = body.get("checkpoint", "")
    prompt = body.get("prompt", "")
    if not checkpoint or not prompt:
        return jsonify({"error": "checkpoint and prompt are required"}), 400
    ok, _ = _require_model(checkpoint)
    if not ok:
        return jsonify({"error": "checkpoint not found or tokenizer missing"}), 404
    try:
        from tiny_llm.tokenizer import decode_ids

        ids = torch.tensor([state.tokenizer.encode(prompt).ids], dtype=torch.long, device=state.device)
        with torch.no_grad(), state.lock:
            logits = state.model(ids)[:, -1, :]
        probs = torch.softmax(logits.float(), dim=-1)
        values, indices = torch.topk(probs, k=min(int(body.get("k", 10)), 50))
        return jsonify({
            "prompt": prompt,
            "top": [{"token": decode_ids(state.tokenizer, [int(i)]), "id": int(i), "prob": round(float(v), 6)}
                    for i, v in zip(indices[0].tolist(), values[0].tolist())],
        })
    except Exception as exc:
        return jsonify({"error": f"probe failed: {exc}"}), 500


@app.post("/api/tokenize")
def api_tokenize():
    body = request.get_json(silent=True) or {}
    text = body.get("text", "")
    if not text:
        return jsonify({"error": "text is required"}), 400
    if state.tokenizer is None:
        # Load tokenizer lazily without a checkpoint.
        from tiny_llm.tokenizer import load_tokenizer
        from dashboard.state import TOKENIZER_PATH
        if not TOKENIZER_PATH.exists():
            return jsonify({"error": "no tokenizer found at data/tokenizer.json"}), 404
        state._tokenizer = load_tokenizer(TOKENIZER_PATH)
    ids = state.tokenizer.encode(text).ids
    return jsonify({
        "ids": ids,
        "tokens": [state.tokenizer.id_to_token(i) for i in ids],
        "decoded": state.tokenizer.decode(ids),
    })


@app.post("/api/eval")
def api_eval():
    body = request.get_json(silent=True) or {}
    checkpoint = body.get("checkpoint", "")
    if not checkpoint:
        return jsonify({"error": "checkpoint is required"}), 400
    ok, _ = _require_model(checkpoint)
    if not ok:
        return jsonify({"error": "checkpoint not found or tokenizer missing"}), 404
    try:
        import numpy as np
        from tiny_llm.evaluate import perplexity

        val = np.load(DATA_DIR / "val.npy")
        with state.lock:
            ppl = perplexity(state.model, val, seq_len=int(body.get("seq_len", 512)),
                             batch_size=int(body.get("batch_size", 4)),
                             device=state.device, max_batches=int(body.get("max_batches", 32)))
        return jsonify({"perplexity": ppl, "checkpoint": checkpoint})
    except Exception as exc:
        return jsonify({"error": f"eval failed: {exc}"}), 500


def main() -> None:
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
