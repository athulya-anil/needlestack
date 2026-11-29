"""Per-query IR metrics. Qrels with score <= 0 count as non-relevant (BEIR/trec_eval convention).
NDCG uses linear gain, matching pytrec_eval and the baseline."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

Qrels = Mapping[str, Mapping[str, int]]
Run = Mapping[str, Sequence[str]]

DEFAULT_CUTOFFS = {"ndcg": 10, "recall": 100, "mrr": 10, "precision": 10}


def _positive(relevant: Mapping[str, int]) -> dict[str, int]:
    pos = {d: r for d, r in relevant.items() if r > 0}
    if not pos:
        raise ValueError("query has no relevant documents")
    return pos


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    _check_k(k)
    pos = _positive(relevant)
    dcg = sum(pos.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(pos.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 100) -> float:
    _check_k(k)
    pos = _positive(relevant)
    return len(pos.keys() & set(ranked[:k])) / len(pos)


def mrr_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    _check_k(k)
    pos = _positive(relevant)
    return next((1.0 / (i + 1) for i, d in enumerate(ranked[:k]) if d in pos), 0.0)


def precision_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    _check_k(k)
    pos = _positive(relevant)
    return sum(d in pos for d in ranked[:k]) / k


METRICS = {"ndcg": ndcg_at_k, "recall": recall_at_k, "mrr": mrr_at_k, "precision": precision_at_k}


def per_query(run: Run, qrels: Qrels, cutoffs: Mapping[str, int] = DEFAULT_CUTOFFS) -> dict[str, dict[str, float]]:
    """Queries in qrels but missing from the run score zero."""
    return {
        qid: {f"{name}@{k}": METRICS[name](run.get(qid, []), rel, k) for name, k in cutoffs.items()}
        for qid, rel in qrels.items()
    }


def evaluate_run(run: Run, qrels: Qrels, cutoffs: Mapping[str, int] = DEFAULT_CUTOFFS) -> dict[str, float]:
    if not qrels:
        raise ValueError("qrels is empty")
    rows = per_query(run, qrels, cutoffs)
    keys = [f"{name}@{k}" for name, k in cutoffs.items()]
    means = {key: sum(r[key] for r in rows.values()) / len(rows) for key in keys}
    return {"n_queries": len(rows), **means}
