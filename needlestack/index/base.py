from __future__ import annotations

from typing import Protocol

import numpy as np


class VectorIndex(Protocol):
    """Inner-product search over L2-normalized float32 vectors.

    search returns (scores, rows) shaped (n_queries, k); missing results have row -1.
    allowed restricts results to those row ids (filtered search)."""

    name: str

    def search(self, queries: np.ndarray, k: int, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]: ...

    def memory_bytes(self) -> int: ...

    def __len__(self) -> int: ...


def as_queries(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return np.ascontiguousarray(q[None, :] if q.ndim == 1 else q)
