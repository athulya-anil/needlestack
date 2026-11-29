"""Collect results/tiers/n{N}/{pipeline}.json into one table.

A rerank pipeline's latency is its first stage's measured latency plus the uncached rerank
cost (constant_costs.json). Adding medians only approximates the median of the sum, but both
parts are reported separately too."""

from __future__ import annotations

import json
from pathlib import Path

SIDE_FILES = {"indexes.json", "constant_costs.json", "run_info.json"}


def _order(name: str) -> int:
    from needlestack.experiments.run_tiers import PIPELINES

    return PIPELINES.index(name) if name in PIPELINES else len(PIPELINES)


def _tier_rows(tier_dir: Path) -> list[dict]:
    results = {p.stem: json.loads(p.read_text()) for p in tier_dir.glob("*.json") if p.name not in SIDE_FILES}
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        row = {
            "n_docs": r["n_docs"], "pipeline": name,
            "ndcg@10": m["ndcg@10"], "recall@100": m["recall@100"], "mrr@10": m["mrr@10"],
            "p50_ms": r.get("latency", {}).get("p50_ms"), "p95_ms": r.get("latency", {}).get("p95_ms"),
        }
        first = r.get("first_stage")
        if first:
            rr = r["rerank_latency"]
            base = results.get(first, {}).get("latency", {})
            row = {
                **row, "rerank_p50_ms": rr["p50_ms"],
                "p50_ms": base["p50_ms"] + rr["p50_ms"] if base else None,
                "p95_ms": base["p95_ms"] + rr["p95_ms"] if base else None,
            }
        rows.append(row)
    return rows


def summarize(tiers_dir: Path) -> list[dict]:
    rows = [row for d in sorted(Path(tiers_dir).glob("n*")) if d.is_dir() for row in _tier_rows(d)]
    return sorted(rows, key=lambda r: (r["n_docs"], _order(r["pipeline"])))


def _ms(x: float | None) -> str:
    return "–" if x is None else f"{x:,.1f}"


def format_table(rows: list[dict]) -> str:
    lines = ["| Docs | Pipeline | NDCG@10 | Recall@100 | p50 ms | p95 ms |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['n_docs']:,} | {r['pipeline']} | {r['ndcg@10'] * 100:.1f} | {r['recall@100'] * 100:.1f} "
            f"| {_ms(r['p50_ms'])} | {_ms(r['p95_ms'])} |"
        )
    return "\n".join(lines)
