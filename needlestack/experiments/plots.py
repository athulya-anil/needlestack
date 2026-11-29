"""Scaling plots from results/tiers.

    python -m needlestack.experiments.plots            # writes results/plots/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from needlestack.experiments.summary import summarize  # noqa: E402

LABELS = {
    "bm25": "BM25", "exact_dense": "Exact dense", "ann_hnsw": "HNSW", "ann_ivf": "IVF-Flat",
    "ann_ivfpq": "IVF-PQ", "hybrid": "Hybrid (RRF)", "partitioned": "Partitioned",
    "dense_rerank": "HNSW + rerank", "hybrid_rerank": "Hybrid + rerank", "full": "Partitioned + rerank",
}
FIRST_STAGE = ["bm25", "exact_dense", "ann_hnsw", "ann_ivf", "ann_ivfpq", "hybrid", "partitioned"]
RERANKED = ["dense_rerank", "hybrid_rerank", "full"]
PALETTE = plt.get_cmap("tab10").colors
COLORS = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(LABELS)}
# label offsets (points) for pipelines whose markers sit close together on the trade-off plot
LABEL_OFFSETS = {"dense_rerank": (-8, -4), "hybrid_rerank": (6, 4), "partitioned": (6, -12)}
INDEX_LABELS = {"exact": "Exact (float32)", "hnsw": "HNSW", "ivf_flat": "IVF-Flat", "ivfpq": "IVF-PQ",
                "bm25": "BM25", "partitions": "Partitions (HNSW + BM25)"}


def _series(rows: list[dict], key: str) -> dict[str, tuple[list[int], list[float]]]:
    out: dict[str, tuple[list[int], list[float]]] = {}
    for r in rows:
        if r.get(key) is None:
            continue
        xs, ys = out.setdefault(r["pipeline"], ([], []))
        xs.append(r["n_docs"])
        ys.append(r[key])
    return out


def _axes(title: str, ylabel: str, logy: bool = False):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Corpus size (docs)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    return fig, ax


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_quality(rows: list[dict], out: Path) -> Path:
    fig, ax = _axes("Quality as the corpus grows", "NDCG@10")
    for name, (xs, ys) in _series(rows, "ndcg@10").items():
        style = "-" if name in RERANKED else "--"
        ax.plot(xs, [y * 100 for y in ys], style, marker="o", color=COLORS.get(name), label=LABELS.get(name, name))
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, out / "ndcg_vs_corpus.png")


def plot_latency(rows: list[dict], out: Path) -> Path:
    fig, ax = _axes("First-stage latency (p50, single thread)", "ms per query", logy=True)
    for name, (xs, ys) in _series([r for r in rows if r["pipeline"] in FIRST_STAGE], "p50_ms").items():
        ax.plot(xs, ys, marker="o", color=COLORS.get(name), label=LABELS.get(name, name))
    ax.legend(fontsize=8)
    return _save(fig, out / "latency_vs_corpus.png")


def plot_tradeoff(rows: list[dict], out: Path) -> Path | None:
    largest = max((r["n_docs"] for r in rows), default=None)
    points = [r for r in rows if r["n_docs"] == largest and r["p50_ms"] is not None]
    if not points:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_xscale("log")
    for r in points:
        name = r["pipeline"]
        dx, dy = LABEL_OFFSETS.get(name, (6, 4))
        ax.scatter(r["p50_ms"], r["ndcg@10"] * 100, s=40, color=COLORS.get(name))
        ax.annotate(LABELS.get(name, name), (r["p50_ms"], r["ndcg@10"] * 100), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8, ha="right" if dx < 0 else "left")
    ax.set_xlim(right=ax.get_xlim()[1] * 3)
    ax.set_xlabel("p50 latency (ms, log scale)")
    ax.set_ylabel("NDCG@10")
    ax.set_title(f"Quality vs latency at {largest:,} docs")
    ax.grid(True, which="both", alpha=0.25)
    return _save(fig, out / "quality_vs_latency.png")


def plot_memory(tiers_dir: Path, out: Path) -> Path | None:
    series: dict[str, tuple[list[int], list[float]]] = {}
    for d in sorted(Path(tiers_dir).glob("n*")):
        path = d / "indexes.json"
        if not (d.is_dir() and path.exists()):
            continue
        n = int(d.name[1:])
        for name, stats in sorted(json.loads(path.read_text()).items()):
            xs, ys = series.setdefault(name, ([], []))
            xs.append(n)
            ys.append(stats["memory_bytes"] / 2**20)
    if not series:
        return None
    fig, ax = _axes("Index size", "MiB", logy=True)
    for name, (xs, ys) in series.items():
        order = sorted(range(len(xs)), key=xs.__getitem__)
        ax.plot([xs[i] for i in order], [ys[i] for i in order], marker="o", label=INDEX_LABELS.get(name, name))
    ax.legend(fontsize=8)
    return _save(fig, out / "index_size_vs_corpus.png")


def make_plots(tiers_dir: Path, out_dir: Path) -> list[Path]:
    rows = summarize(tiers_dir)
    if not rows:
        raise FileNotFoundError(f"no tier results under {tiers_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    made = [plot_quality(rows, out_dir), plot_latency(rows, out_dir),
            plot_tradeoff(rows, out_dir), plot_memory(tiers_dir, out_dir)]
    return [p for p in made if p is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers-dir", type=Path, default=Path("results/tiers"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = ap.parse_args()
    for path in make_plots(args.tiers_dir, args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
