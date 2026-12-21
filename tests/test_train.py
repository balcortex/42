import math

from tiny_llm.config import TrainConfig
from tiny_llm.train import lr_at


def test_lr_warmup_and_cosine():
    cfg = TrainConfig(max_steps=100, warmup_steps=10, learning_rate=1e-3, min_lr_ratio=0.1)
    assert lr_at(0, cfg) < lr_at(9, cfg) <= 1e-3
    assert lr_at(50, cfg) < lr_at(10, cfg)
    assert math.isclose(lr_at(99, cfg), 1e-4, rel_tol=0.2)


def test_train_config_from_yaml(tmp_path):
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text("vocab_size: 64\nn_layer: 2\nn_embd: 32\nn_head: 4\nn_kv_head: 2\nintermediate_size: 64\n")
    train_yaml = tmp_path / "train.yaml"
    train_yaml.write_text(f"model: model.yaml\nmax_steps: 5\n")
    cfg = TrainConfig.from_yaml(train_yaml)
    assert cfg.model_config.vocab_size == 64
    assert cfg.max_steps == 5
