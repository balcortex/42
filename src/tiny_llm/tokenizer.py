"""BPE tokenizer training and loading via the `tokenizers` library."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

# Clean special tokens (no spaces inside the angle brackets).
EOS = "< |endoftext|>"
PAD = "< |pad|>"
UNK = "< |unk|>"
SPECIALS = [EOS, PAD, UNK]


def train_tokenizer(
    files: list[str],
    out_path: str | Path,
    vocab_size: int = 32768,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on the given text files."""
    tokenizer = Tokenizer(BPE(unk_token=UNK))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        show_progress=True,
    )
    tokenizer.train(files=files, trainer=trainer)
    # ByteLevel pre-tokenizer without a matching decoder leaves raw Ġ tokens.
    tokenizer.decoder = ByteLevelDecoder()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_text(tokenizer: Tokenizer, text: str, add_eos: bool = True) -> list[int]:
    """Encode text; appends the EOS token id when requested."""
    ids = tokenizer.encode(text).ids
    if add_eos:
        ids = ids + [tokenizer.token_to_id(EOS)]
    return ids


def decode_ids(tokenizer: Tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True)
