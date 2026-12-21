"""BPE tokenizer training and loading via the `tokenizers` library."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIALS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]


def train_tokenizer(
    files: list[str],
    out_path: str | Path,
    vocab_size: int = 32768,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on the given text files."""
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        show_progress=True,
    )
    tokenizer.train(files=files, trainer=trainer)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))
