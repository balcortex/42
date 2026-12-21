"""Config dataclasses for model and training, loadable from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    n_layer: int = 24
    n_embd: int = 1024
    n_head: int = 16
    n_kv_head: int = 4
    intermediate_size: int = 2816
    max_seq_len: int = 1024
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.n_embd % 2 != 0:
            raise ValueError("n_embd must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def num_params(self) -> int:
        """Rough param count (excludes the embedding, added separately)."""
        emb = self.vocab_size * self.n_embd
        per_layer = (
            3 * self.n_embd * self.n_embd  # q, k, v projections (approx w/o GQA split)
            + self.n_embd * self.n_embd  # o projection
            + 3 * self.n_embd * self.intermediate_size  # SwiGLU up/gate/down
            + 2 * self.n_embd  # norms
        )
        # Correct q/k/v for GQA: q = n_embd*head_dim, k/v = n_kv_head*head_dim
        per_layer = (
            self.n_embd * self.head_dim * self.n_head  # q
            + 2 * self.n_embd * self.head_dim * self.n_kv_head  # k, v
            + self.n_embd * self.n_embd  # o
            + 3 * self.n_embd * self.intermediate_size
            + 2 * self.n_embd
        )
        total = emb + self.n_layer * per_layer + self.n_embd  # final norm
        if not self.tie_embeddings:
            total += emb
        return total

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class TrainConfig:
    model_config: ModelConfig = field(default_factory=ModelConfig)
    output_dir: str = "runs/smoke"
    data_path: str | None = None
    val_path: str | None = None
    eval_every: int = 0
    max_steps: int = 100
    warmup_steps: int = 10
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    micro_batch_size: int = 4
    grad_accum_steps: int = 8
    seq_len: int = 512
    bf16: bool = True
    gradient_checkpointing: bool = False
    save_every: int = 50
    log_every: int = 10
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        model_spec = data.pop("model", None)
        if isinstance(model_spec, str):
            # Path to a separate model YAML, resolved relative to the train config.
            model_cfg = ModelConfig.from_yaml(path.parent / model_spec)
        elif isinstance(model_spec, dict):
            model_cfg = ModelConfig(**model_spec)
        else:
            model_cfg = ModelConfig()
        return cls(model_config=model_cfg, **data)
