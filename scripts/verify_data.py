import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_llm.tokenizer import decode_ids, encode_text, load_tokenizer

tok = load_tokenizer("data/tokenizer.json")
print("vocab size:", tok.get_vocab_size())
sample = "The quick brown fox.\n\ndef add(a, b):\n    return a + b\n"
ids = encode_text(tok, sample)
print("round-trip ok:", decode_ids(tok, ids) == sample)
print("sample ids:", ids[:20])

for name in ["train", "val"]:
    arr = np.load(f"data/{name}.npy")
    print(f"{name}.npy: dtype={arr.dtype} len={len(arr):,} max_id={arr.max()}")

# Check EOS appears regularly (documents separated by EOS)
train = np.load("data/train.npy")
eos = tok.token_to_id("< |endoftext|>")
print("EOS id:", eos, "EOS count in train:", int((train == eos).sum()))
