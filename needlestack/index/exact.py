from __future__ import annotations

import numpy as np

from needlestack.index.base import as_queries


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k of a (m, n) score matrix, sorted descending. Pads with -1 when n < k."""
    m, n = scores.shape
    kk = min(k, n)
    if kk == 0:
        return np.full((m, k), -np.inf, np.float32), np.full((m, k), -1, np.int64)
    part = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    rows = np.take_along_axis(part, order, axis=1).astype(np.int64)
    vals = np.take_along_axis(part_scores, order, axis=1).astype(np.float32)
    if kk < k:
        rows = np.pad(rows, ((0, 0), (0, k - kk)), constant_values=-1)
        vals = np.pad(vals, ((0, 0), (0, k - kk)), constant_values=-np.inf)
    return vals, rows


class ExactIndex:
    """Brute-force cosine: one matrix-vector product over every doc. The O(N) baseline."""

    name = "exact"

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, queries: np.ndarray, k: int, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = as_queries(queries)
        if allowed is None:
            return top_k(q @ self.vectors.T, k)
        allowed = np.asarray(allowed, dtype=np.int64)
        vals, local = top_k(q @ self.vectors[allowed].T, k)
        rows = np.where(local >= 0, allowed[np.clip(local, 0, None)], -1)
        return vals, rows

    def memory_bytes(self) -> int:
        return int(self.vectors.nbytes)

    def __len__(self) -> int:
        return len(self.vectors)
