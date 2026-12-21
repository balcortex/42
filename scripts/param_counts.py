import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_llm.config import ModelConfig
from tiny_llm.model import TinyLLM

for name in ["model_small.yaml", "model_main.yaml", "model_large.yaml"]:
    cfg = ModelConfig.from_yaml(Path("configs") / name)
    model = TinyLLM(cfg)
    print(f"{name}: {model.num_params():,} params, "
          f"BF16 weights ~{model.num_params() * 2 / 1e9:.2f} GB")
