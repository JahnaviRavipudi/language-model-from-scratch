from pathlib import Path

import pytest

from transformer_lm.tokenizer import BPETokenizer

ARTIFACT = Path(__file__).resolve().parents[1] / "transformer_lm" / "artifacts" / "tokenizer.json"
CORPUS = "the cat sat on the mat. the cat ate the rat. " * 20


@pytest.mark.parametrize(
    "text",
    ["Once upon a time, there was a little girl.", "héllo wörld", "emoji 🙂 and 世界", "", " "],
)
def test_round_trip(text):
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    assert tok.decode(tok.encode(text)) == text


def test_never_produces_unknown_ids():
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    ids = tok.encode("completely unseen text: zxqv 12345 ¿?")
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_training_is_deterministic():
    a = BPETokenizer.train(CORPUS, vocab_size=300)
    b = BPETokenizer.train(CORPUS, vocab_size=300)
    assert a.merges == b.merges


def test_merges_compress_the_training_text():
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    assert len(tok.encode(CORPUS)) < len(CORPUS.encode("utf-8")) / 2


def test_stops_when_no_pair_repeats():
    tok = BPETokenizer.train("abcdef", vocab_size=400)
    assert tok.merges == []
    assert tok.vocab_size == 256


def test_rejects_vocab_below_byte_range():
    with pytest.raises(ValueError):
        BPETokenizer.train(CORPUS, vocab_size=100)


def test_save_and_load(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    path = tmp_path / "tok.json"
    tok.save(str(path))
    loaded = BPETokenizer.load(str(path))
    assert loaded.merges == tok.merges
    assert loaded.encode(CORPUS) == tok.encode(CORPUS)


def test_committed_artifact_loads_and_round_trips():
    tok = BPETokenizer.load(str(ARTIFACT))
    text = "Once upon a time, there was a little girl named Lily."
    assert tok.vocab_size == 1024
    assert tok.decode(tok.encode(text)) == text
