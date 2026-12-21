"""Entry point: train from a YAML config. Usage: python scripts/train.py configs/train_smoke.yaml"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_llm.config import TrainConfig  # noqa: E402
from tiny_llm.train import train  # noqa: E402


def main() -> None:
    cfg = TrainConfig.from_yaml(sys.argv[1] if len(sys.argv) > 1 else "configs/train_smoke.yaml")
    print(f"model: {cfg.model_config.num_params:,} params, "
          f"{cfg.model_config.vocab_size} vocab, {cfg.model_config.n_layer} layers")
    result = train(cfg)
    print(f"done: {result}")


if __name__ == "__main__":
    main()
