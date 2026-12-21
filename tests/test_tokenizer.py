import pytest

from tiny_llm.tokenizer import decode_ids, encode_text, train_tokenizer

CORPUS = [
    "The quick brown fox jumps over the lazy dog. " * 20,
    "def add(a, b):\n    return a + b\n" * 20,
    "Python is a widely used programming language. " * 20,
]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    corpus_file = tmp_path_factory.mktemp("data") / "corpus.txt"
    corpus_file.write_text("\n".join(CORPUS), encoding="utf-8")
    return train_tokenizer([str(corpus_file)], tmp_path_factory.mktemp("out") / "tok.json", vocab_size=256)


def test_round_trip(tokenizer):
    text = "The quick brown fox.\n\ndef add(a, b):\n    return a + b\n"
    assert decode_ids(tokenizer, encode_text(tokenizer, text)) == text


def test_eos_appended(tokenizer):
    ids = encode_text(tokenizer, "hello", add_eos=True)
    assert ids[-1] == tokenizer.token_to_id("< |endoftext|>")


def test_eos_optional(tokenizer):
    ids = encode_text(tokenizer, "hello", add_eos=False)
    assert ids[-1] != tokenizer.token_to_id("< |endoftext|>")
