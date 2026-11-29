from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from needlestack.eval.metrics import DEFAULT_CUTOFFS, evaluate_run, per_query
from needlestack.pipelines.base import Pipeline, Query, SearchResult

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    text: str
    domain: str
    vector: np.ndarray | None = None

    def as_query(self) -> Query:
        return Query(self.text, self.vector)


def latency_summary(ms: Sequence[float]) -> dict[str, float]:
    if not ms:
        return {}
    a = np.asarray(ms)
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
    }


def run_pipeline(
    pipeline: Pipeline,
    queries: Sequence[EvalQuery],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
    warmup: int = 0,
    cutoffs: Mapping[str, int] = DEFAULT_CUTOFFS,
) -> dict:
    """Search every query once, timed. Warmup queries run first and are discarded."""
    for q in queries[:warmup]:
        pipeline.search(q.as_query(), k)

    run: dict[str, list[str]] = {}
    totals: list[float] = []
    per_stage: dict[str, list[float]] = defaultdict(list)
    funnel: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for q in queries:
        res: SearchResult = pipeline.search(q.as_query(), k)
        run[q.query_id] = res.doc_ids
        totals.append(res.latency_ms)
        for s in res.stages:
            per_stage[s.name].append(s.latency_ms)
            funnel[s.name].append((s.n_in, s.n_out))

    judged = {q.query_id: qrels[q.query_id] for q in queries}
    rows = per_query(run, judged, cutoffs)
    by_domain: dict[str, dict] = {}
    for domain in sorted({q.domain for q in queries}):
        ids = [q.query_id for q in queries if q.domain == domain]
        by_domain[domain] = evaluate_run({i: run[i] for i in ids}, {i: judged[i] for i in ids}, cutoffs)

    return {
        "pipeline": pipeline.name,
        "k": k,
        "metrics": evaluate_run(run, judged, cutoffs),
        "metrics_by_domain": by_domain,
        "latency": latency_summary(totals),
        "stages": {
            name: {
                **latency_summary(ms),
                "mean_n_in": float(np.mean([a for a, _ in funnel[name]])),
                "mean_n_out": float(np.mean([b for _, b in funnel[name]])),
            }
            for name, ms in per_stage.items()
        },
        "per_query": rows,
        "run": run,
    }
