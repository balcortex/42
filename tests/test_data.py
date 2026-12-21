import numpy as np
import torch

from tiny_llm.data import PackedTokenDataset, make_synthetic_tokens, save_tokens, load_tokens


def test_synthetic_tokens_deterministic():
    a = make_synthetic_tokens(256, 1000, seed=7)
    b = make_synthetic_tokens(256, 1000, seed=7)
    np.testing.assert_array_equal(a, b)


def test_packed_dataset_shape():
    tokens = make_synthetic_tokens(256, 10_000, seed=1)
    ds = PackedTokenDataset(tokens, seq_len=16)
    item = ds[0]
    assert item.shape == (17,)
    assert item.dtype == torch.long


def test_token_save_load_roundtrip(tmp_path):
    tokens = make_synthetic_tokens(256, 1000, seed=2)
    path = tmp_path / "tokens.npy"
    save_tokens(tokens, path)
    np.testing.assert_array_equal(load_tokens(path), tokens)
