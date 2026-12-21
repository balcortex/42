"""Build the tokenizer + tokenized train/val files. Usage:

    python scripts/build_data.py              # full run (100k English + 50k code docs)
    python scripts/build_data.py --small      # quick smoke version (2k docs, vocab 4096)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_llm.pipeline import build_tokenizer_and_data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true", help="Quick smoke version")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    if args.small:
        result = build_tokenizer_and_data(
            data_dir=args.data_dir,
            vocab_size=4096,
            tokenizer_docs=2000,
            english_docs=2000,
            code_docs=1000,
            val_docs=200,
        )
    else:
        result = build_tokenizer_and_data(data_dir=args.data_dir)
    print("Done:", result)


if __name__ == "__main__":
    main()
