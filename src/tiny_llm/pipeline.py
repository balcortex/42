"""Stream HF datasets -> filter -> tokenize -> packed uint16 .npy files.

Sources (all public, no gating):
- English: HuggingFaceFW/fineweb-edu (sample-10BT)
- Code:    codeparrot/codeparrot-clean (Python, `content` field)

Output layout (git-ignored):
    data/tokenizer.json
    data/tokenizer_train.txt   (corpus the BPE was trained on)
    data/train.npy              (packed token ids, train split)
    data/val.npy                (held-out split)
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from tiny_llm.tokenizer import encode_text, train_tokenizer

ENGLISH = ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text")
CODE = ("codeparrot/codeparrot-clean", None, "content")

# Filter thresholds: drop empty / absurdly long documents.
MIN_CHARS = 100
MAX_CHARS = 200_000


def iter_documents(source: tuple[str, str | None, str], limit: int) -> Iterable[str]:
    """Yield filtered documents from a streaming HF dataset."""
    name, config, field = source
    if config:
        ds = load_dataset(name, config, split="train", streaming=True)
    else:
        ds = load_dataset(name, split="train", streaming=True)
    n = 0
    for row in ds:
        text = row.get(field) or ""
        if MIN_CHARS <= len(text) <= MAX_CHARS:
            yield text
            n += 1
            if n >= limit:
                return


def write_corpus(
    sources: list[tuple[tuple, int]], out_path: str | Path
) -> Path:
    """Write a plain-text corpus (one doc per line) for BPE training.

    `sources` is a list of (source, max_docs) pairs; each source contributes
    up to `max_docs` documents in stream order.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for source, max_docs in sources:
            for doc in iter_documents(source, max_docs):
                f.write(doc.replace("\n", " ") + "\n")
    return out_path


def encode_corpus_to_ids(
    tokenizer: Tokenizer,
    source: tuple[str, str | None, str],
    limit: int,
    eos_id: int,
) -> np.ndarray:
    """Tokenize a stream of documents into a single uint16 array."""
    ids: list[int] = []
    for doc in iter_documents(source, limit):
        ids.extend(encode_text(tokenizer, doc))
    return np.array(ids, dtype=np.uint16)


def build_tokenizer_and_data(
    data_dir: str | Path = "data",
    vocab_size: int = 32768,
    tokenizer_docs: int = 20_000,
    english_docs: int = 100_000,
    code_docs: int = 50_000,
    val_docs: int = 2_000,
) -> dict[str, Path]:
    """Full Phase-2 pipeline: tokenizer + train/val .npy files."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1) Tokenizer corpus: 70% English / 30% code by document count.
    corpus_path = data_dir / "tokenizer_train.txt"
    print("Building tokenizer corpus...")
    write_corpus(
        [(ENGLISH, int(tokenizer_docs * 0.7)), (CODE, int(tokenizer_docs * 0.3))],
        corpus_path,
    )

    # 2) Train the BPE tokenizer.
    tok_path = data_dir / "tokenizer.json"
    print(f"Training BPE tokenizer (vocab_size={vocab_size})...")
    tokenizer = train_tokenizer([str(corpus_path)], tok_path, vocab_size=vocab_size)
    eos_id = tokenizer.token_to_id("< |endoftext|>")
    assert eos_id is not None, "EOS special token missing after training"

    # 3) Tokenize training data: 70% English / 30% code, then a held-out val set.
    print("Tokenizing English (train)...")
    english_ids = encode_corpus_to_ids(tokenizer, ENGLISH, english_docs, eos_id)
    print("Tokenizing code (train)...")
    code_ids = encode_corpus_to_ids(tokenizer, CODE, code_docs, eos_id)

    # Interleave English and code so batches see both.
    rng = np.random.default_rng(42)
    train_ids = np.concatenate([english_ids, code_ids])
    rng.shuffle(train_ids)
    np.save(data_dir / "train.npy", train_ids)
    print(f"  train.npy: {len(train_ids):,} tokens")

    print("Tokenizing val...")
    val_ids = encode_corpus_to_ids(tokenizer, ENGLISH, val_docs, eos_id)
    np.save(data_dir / "val.npy", val_ids)
    print(f"  val.npy: {len(val_ids):,} tokens")

    return {
        "tokenizer": tok_path,
        "corpus": corpus_path,
        "train": data_dir / "train.npy",
        "val": data_dir / "val.npy",
    }
