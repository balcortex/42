"""Shared, lazily-loaded model/tokenizer state for the dashboard server."""

from __future__ import annotations

import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
VAL_PATH = DATA_DIR / "val.npy"


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._model = None
        self._model_path: str | None = None
        self._tokenizer = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def device(self) -> torch.device:
        return self._device

    def load(self, checkpoint: str | Path) -> None:
        """Load a checkpoint (and the tokenizer) if not already loaded."""
        checkpoint = str(Path(checkpoint).resolve())
        with self.lock:
            if self._model is not None and self._model_path == checkpoint:
                return
            from tiny_llm.config import ModelConfig
            from tiny_llm.model import TinyLLM
            from tiny_llm.tokenizer import load_tokenizer

            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            cfg = ModelConfig(**ckpt["config"])
            model = TinyLLM(cfg)
            model.load_state_dict(ckpt["model"])
            model.to(self._device).eval()
            self._model = model
            self._model_path = checkpoint
            if TOKENIZER_PATH.exists():
                self._tokenizer = load_tokenizer(TOKENIZER_PATH)
            print(f"[dashboard] loaded {checkpoint} on {self._device}")

    @property
    def model(self):
        return self._model

    @property
    def model_path(self) -> str | None:
        return self._model_path

    @property
    def tokenizer(self):
        return self._tokenizer
