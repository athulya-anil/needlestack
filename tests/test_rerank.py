import numpy as np

from needlestack.rerank import rerank
from needlestack.rerank.cache import CachedReranker


class LenReranker:
    name = "len"

    def __init__(self):
        self.seen = []

    def score(self, query, doc_ids, doc_texts):
        self.seen.extend(doc_ids)
        return np.array([len(t) for t in doc_texts], dtype=np.float32)


def test_rerank_orders_by_score_and_truncates():
    out = rerank(LenReranker(), "q", ["a", "b", "c"], ["xx", "xxxx", "x"], k=2)
    assert [d for d, _ in out] == ["b", "a"]


def test_rerank_ties_keep_input_order():
    out = rerank(LenReranker(), "q", ["a", "b", "c"], ["x", "x", "x"], k=3)
    assert [d for d, _ in out] == ["a", "b", "c"]


def test_rerank_empty():
    assert rerank(LenReranker(), "q", [], [], k=5) == []


def test_cache_only_scores_new_pairs(tmp_path):
    inner = LenReranker()
    cached = CachedReranker(inner, tmp_path / "s.sqlite")
    first = cached.score("q", ["a", "b"], ["xx", "xxx"])
    second = cached.score("q", ["b", "c", "a"], ["xxx", "x", "xx"])
    assert inner.seen == ["a", "b", "c"]
    assert second.tolist() == [3, 1, 2]
    assert first.tolist() == [2, 3]
    assert (cached.hits, cached.misses) == (2, 3)


def test_cache_is_per_query_and_persists(tmp_path):
    db = tmp_path / "s.sqlite"
    c1 = CachedReranker(LenReranker(), db)
    c1.score("q1", ["a"], ["xx"])
    c1.close()
    inner = LenReranker()
    c2 = CachedReranker(inner, db)
    c2.score("q1", ["a"], ["xx"])
    c2.score("q2", ["a"], ["xx"])
    assert inner.seen == ["a"]
