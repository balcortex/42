"""Dataset helpers: synthetic text and packed token-id files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Small corpus for smoke tests only (not real training data).
SYNTHETIC_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "def greet(name):\n    return f'Hello, {name}!'\n"
    "Python is a widely used programming language. "
    "print('hello world')\n"
    "Training a language model from scratch teaches the model to predict "
    "the next token given the previous tokens. "
    "import torch\n"
    "x = torch.randn(3, 4)\n"
    "The capital of France is Paris. The sun rises in the east. "
    "def add(a, b):\n    return a + b\n"
    "Learning from data is how neural networks improve over time. "
) * 50


def make_synthetic_tokens(vocab_size: int = 256, n: int = 200_000, seed: int = 42) -> np.ndarray:
    """Deterministic pseudo-random token stream for smoke tests."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab_size, size=n, dtype=np.uint16)


class PackedTokenDataset(Dataset):
    """Random windows over a flat uint16 token array, shifted for next-token prediction."""

    def __init__(self, tokens: np.ndarray, seq_len: int) -> None:
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(1, (len(self.tokens) - 1) // (self.seq_len + 1))

    def __getitem__(self, i: int) -> torch.Tensor:
        start = i * (self.seq_len + 1)
        chunk = self.tokens[start : start + self.seq_len + 1]
        if len(chunk) < self.seq_len + 1:  # pad the tail with zeros
            chunk = np.concatenate([chunk, np.zeros(self.seq_len + 1 - len(chunk), dtype=np.uint16)])
        return torch.tensor(chunk, dtype=torch.long)


def load_tokens(path: str | Path) -> np.ndarray:
    return np.load(path)


def save_tokens(tokens: np.ndarray, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, tokens)
