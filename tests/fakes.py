"""Deterministic stand-ins for the embedding model and the reranker, shared by tests."""

import hashlib

import numpy as np

DIM = 32


class HashEncoder:
    """Bag-of-words hashed into DIM buckets, so word overlap means cosine similarity."""

    device = "cpu"

    def _vec(self, text):
        v = np.zeros(DIM, np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_docs(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_queries(self, texts):
        return self.encode_docs(texts)


class OverlapReranker:
    name = "overlap"

    def __init__(self):
        self.calls = 0

    def score(self, query, doc_ids, doc_texts):
        self.calls += 1
        q = set(query.split())
        return np.array([len(q & set(t.split())) for t in doc_texts], np.float32)
