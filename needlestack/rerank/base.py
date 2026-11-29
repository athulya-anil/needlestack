from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class Reranker(Protocol):
    name: str

    def score(self, query: str, doc_ids: Sequence[str], doc_texts: Sequence[str]) -> np.ndarray: ...


def rerank(
    reranker: Reranker,
    query: str,
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    k: int,
) -> list[tuple[str, float]]:
    if not doc_ids:
        return []
    scores = reranker.score(query, doc_ids, doc_texts)
    # stable sort so ties keep first-stage order
    order = np.argsort(-scores, kind="stable")[:k]
    return [(doc_ids[i], float(scores[i])) for i in order]
