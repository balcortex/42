"""tiny_llm: train a tiny LLM from scratch on a single consumer GPU."""

from tiny_llm.config import ModelConfig, TrainConfig
from tiny_llm.model import TinyLLM

__all__ = ["ModelConfig", "TrainConfig", "TinyLLM"]
