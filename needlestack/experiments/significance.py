"""Paired bootstrap confidence intervals for pipeline comparisons, from the per-query
scores in results/tiers/n{N}/{pipeline}.json.

    python -m needlestack.experiments.significance     # writes results/tiers/comparisons.{json,md}

Queries are resampled with replacement and the same resample is applied to both pipelines,
so the interval reflects the per-query difference rather than the spread of either score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

N_RESAMPLES = 10_000
CONFIDENCE = 0.95

# (baseline, challenger, question it answers)
COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("exact_dense", "ann_hnsw", "cost of approximate search (HNSW)"),
    ("exact_dense", "ann_ivf", "cost of approximate search (IVF)"),
    ("ann_ivf", "ann_ivfpq", "cost of product quantization"),
    ("ann_hnsw", "hybrid", "adding BM25 with RRF"),
    ("ann_hnsw", "dense_rerank", "gain from reranking"),
    ("dense_rerank", "hybrid_rerank", "adding BM25 before reranking"),
    ("hybrid", "partitioned", "routing to 4 of 16 partitions"),
)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int = N_RESAMPLES,
                     confidence: float = CONFIDENCE, seed: int = 0) -> dict:
    """Mean of b - a with a percentile bootstrap interval and a two-sided p-value."""
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("expected two non-empty score vectors of equal length")
    diff = b - a
    idx = np.random.default_rng(seed).integers(0, diff.size, size=(n_resamples, diff.size))
    means = diff[idx].mean(axis=1)
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(means, [tail, 1 - tail])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"delta": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0))}


def _scores(path: Path, metric: str) -> dict[str, float]:
    return {q: s[metric] for q, s in json.loads(path.read_text())["per_query"].items()}


def compare_tier(tier_dir: Path, comparisons: Sequence[tuple[str, str, str]] = COMPARISONS,
                 metric: str = "ndcg@10") -> list[dict]:
    rows = []
    for base, challenger, question in comparisons:
        pa, pb = tier_dir / f"{base}.json", tier_dir / f"{challenger}.json"
        if not (pa.exists() and pb.exists()):
            continue
        a, b = _scores(pa, metric), _scores(pb, metric)
        if a.keys() != b.keys():
            raise ValueError(f"{tier_dir.name}: {base} and {challenger} were scored on different queries")
        qids = sorted(a)
        stats = paired_bootstrap(np.array([a[q] for q in qids]), np.array([b[q] for q in qids]))
        rows.append({"n_docs": int(tier_dir.name[1:]), "baseline": base, "challenger": challenger,
                     "question": question, "metric": metric, "n_queries": len(qids), **stats})
    return rows


def compare_all(tiers_dir: Path, metric: str = "ndcg@10") -> list[dict]:
    dirs = sorted((d for d in Path(tiers_dir).glob("n*") if d.is_dir()), key=lambda d: int(d.name[1:]))
    return [row for d in dirs for row in compare_tier(d, metric=metric)]


def format_table(rows: list[dict]) -> str:
    lines = ["| Docs | Comparison | Δ NDCG@10 | 95% CI | p |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['n_docs']:,} | {r['challenger']} vs {r['baseline']} | {r['delta'] * 100:+.1f} "
            f"| [{r['ci_low'] * 100:+.1f}, {r['ci_high'] * 100:+.1f}] | {r['p_value']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers-dir", type=Path, default=Path("results/tiers"))
    ap.add_argument("--metric", default="ndcg@10")
    args = ap.parse_args()
    rows = compare_all(args.tiers_dir, args.metric)
    (args.tiers_dir / "comparisons.json").write_text(json.dumps(rows, indent=2))
    table = format_table(rows)
    (args.tiers_dir / "comparisons.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
