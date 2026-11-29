import numpy as np
import pytest

from needlestack.config import EmbeddingConfig
from needlestack.embed.sharded import embed_corpus, load_embeddings

DIM = 4


class FakeEncoder:
    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after

    def encode_docs(self, texts):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("simulated crash")
        self.calls += 1
        return np.array([[len(t), 1, 0, 0] for t in texts], dtype=np.float32)

    def encode_queries(self, texts):
        return self.encode_docs(texts)


def _cfg(shard_size=3):
    return EmbeddingConfig(dim=DIM, shard_size=shard_size)


def _corpus(n=10):
    return [f"d{i}" for i in range(n)], ["x" * (i + 1) for i in range(n)]


def test_embeds_all_rows_in_order(tmp_path):
    ids, texts = _corpus()
    out = embed_corpus(ids, texts, tmp_path, FakeEncoder(), _cfg())
    assert out.shape == (10, DIM)
    assert out[:, 0].tolist() == [len(t) for t in texts]


def test_resumes_after_crash_without_recomputing(tmp_path):
    ids, texts = _corpus()
    with pytest.raises(RuntimeError):
        embed_corpus(ids, texts, tmp_path, FakeEncoder(fail_after=2), _cfg())
    assert len(list(tmp_path.glob("shard_*.npy"))) == 2

    resumed = FakeEncoder()
    out = embed_corpus(ids, texts, tmp_path, resumed, _cfg())
    assert resumed.calls == 2
    assert np.array_equal(out, load_embeddings(tmp_path))


def test_rejects_cache_from_different_corpus(tmp_path):
    ids, texts = _corpus()
    embed_corpus(ids, texts, tmp_path, FakeEncoder(), _cfg())
    with pytest.raises(ValueError, match="different corpus"):
        embed_corpus(ids[::-1], texts, tmp_path, FakeEncoder(), _cfg())


def test_empty_text_gets_placeholder(tmp_path):
    seen = []

    class Spy(FakeEncoder):
        def encode_docs(self, texts):
            seen.extend(texts)
            return super().encode_docs(texts)

    embed_corpus(["a", "b"], ["  ", "hi"], tmp_path, Spy(), _cfg())
    assert seen[0] == "[empty document]"


def test_load_missing_shard_raises(tmp_path):
    ids, texts = _corpus()
    embed_corpus(ids, texts, tmp_path, FakeEncoder(), _cfg())
    (tmp_path / "shard_00001.npy").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        load_embeddings(tmp_path)


def test_growing_corpus_reuses_full_shards_and_rebuilds_partial(tmp_path):
    ids, texts = _corpus(10)
    embed_corpus(ids[:7], texts[:7], tmp_path, FakeEncoder(), _cfg())  # shards: 3, 3, 1
    grown = FakeEncoder()
    out = embed_corpus(ids, texts, tmp_path, grown, _cfg())
    assert grown.calls == 2  # partial shard 2 rebuilt, shard 3 new
    assert out[:, 0].tolist() == [len(t) for t in texts]


def test_load_prefix(tmp_path):
    ids, texts = _corpus(10)
    embed_corpus(ids, texts, tmp_path, FakeEncoder(), _cfg())
    assert load_embeddings(tmp_path, 5).shape == (5, DIM)
    with pytest.raises(FileNotFoundError):
        load_embeddings(tmp_path, 11)


def test_rejects_different_model(tmp_path):
    ids, texts = _corpus(4)
    embed_corpus(ids, texts, tmp_path, FakeEncoder(), _cfg())
    with pytest.raises(ValueError, match="built with"):
        embed_corpus(ids, texts, tmp_path, FakeEncoder(), EmbeddingConfig(dim=DIM, shard_size=3, model="other"))
