import numpy as np
import pytest

from needlestack.index.bm25 import BM25Index

DOCS = [
    "the roth ira contribution limit for this year",
    "how to file form 1099-misc as a freelancer",
    "emergency fund in a high yield savings account",
    "index funds have low expense ratios",
    "cats are popular pets",
]


@pytest.fixture(scope="module")
def index():
    return BM25Index.build(DOCS, k1=1.5, b=0.75, method="lucene", stemmer="english")


def test_exact_term_match(index):
    _, rows = index.search(["1099-misc freelancer"], k=3)
    assert rows[0, 0] == 1


def test_stemming_matches_inflections(index):
    _, rows = index.search(["contributions"], k=1)
    assert rows[0, 0] == 0


def test_no_match_returns_minus_one(index):
    _, rows = index.search(["zebra"], k=3)
    assert (rows == -1).all()


def test_k_larger_than_corpus_is_padded(index):
    scores, rows = index.search(["fund"], k=10)
    assert rows.shape == (1, 10)
    assert (rows[0, len(DOCS):] == -1).all()


def test_allowed_mask_excludes_other_rows(index):
    _, rows = index.search(["fund savings index"], k=5, allowed=np.array([3]))
    assert rows[0, 0] == 3
    assert (rows[0, 1:] == -1).all()


def test_save_load_roundtrip(index, tmp_path):
    index.save(tmp_path / "bm25")
    loaded = BM25Index.load(tmp_path / "bm25")
    a = index.search(["roth ira"], k=3)
    b = loaded.search(["roth ira"], k=3)
    assert np.array_equal(a[1], b[1])
    assert loaded.memory_bytes() > 0


def test_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        BM25Index.load(tmp_path / "nope")
