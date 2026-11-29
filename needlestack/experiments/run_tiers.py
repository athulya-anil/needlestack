"""Run every retrieval pipeline at every corpus tier and record quality, latency, build
time and index size.

    python -m needlestack.experiments.run_tiers                        # all tiers, all pipelines
    python -m needlestack.experiments.run_tiers --tiers 10000 --max-queries 50   # quick check

Results go to results/tiers/n{N}/{pipeline}.json, one file per (tier, pipeline), plus
results/tiers/summary.{json,md}. A file that
already exists is skipped, so an interrupted run picks up where it stopped (--force redoes it).

Every pipeline returns candidate_k docs per query, so NDCG@10 and recall@100 come from the
same ranking. Query embeddings are computed once up front, and reranker scores come from a
cache shared across tiers (a score depends only on query and doc). Both costs are the same at
every tier, so they are timed separately (constant_costs.json) rather than per pipeline.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from needlestack.config import Config, load_config
from needlestack.embed.sharded import Encoder
from needlestack.eval.harness import EvalQuery, latency_summary, run_pipeline
from needlestack.experiments.components import Components, faiss_threads
from needlestack.pipelines.base import DocStore, Pipeline
from needlestack.pipelines.bm25 import BM25Pipeline
from needlestack.pipelines.dense import DensePipeline
from needlestack.pipelines.full import RerankPipeline
from needlestack.pipelines.hybrid import HybridPipeline
from needlestack.pipelines.partitioned import PartitionedPipeline
from needlestack.rerank import Reranker

log = logging.getLogger("needlestack.experiments")

PROBE_QUERIES = 50


@dataclass(frozen=True)
class TierContext:
    cfg: Config
    n: int
    docs: DocStore
    vectors: np.ndarray
    queries: tuple[EvalQuery, ...]
    qrels: Mapping[str, Mapping[str, int]]
    encoder: Encoder
    reranker: Reranker
    meta: Mapping[str, Any] = field(default_factory=dict)  # merged into every result, e.g. hardware


Indexes = Mapping[str, Any]


@dataclass(frozen=True)
class Spec:
    needs: tuple[str, ...]
    build: Callable[[TierContext, Indexes], Pipeline]
    first_stage: str | None = None  # set for rerank pipelines


def _dense(name: str, index: str) -> Spec:
    return Spec((index,), lambda c, ix: DensePipeline(name, c.encoder, ix[index], c.docs))


def _hybrid(c: TierContext, ix: Indexes) -> Pipeline:
    p = c.cfg.pipeline
    return HybridPipeline(c.encoder, ix["hnsw"], ix["bm25"], c.docs, p.candidate_k, p.rrf_k)


def _partitioned(c: TierContext, ix: Indexes) -> Pipeline:
    ps, p = ix["partitions"], c.cfg.pipeline
    return PartitionedPipeline(c.encoder, ps.partitioning, ps.shards, c.docs,
                               c.cfg.partitions.n_probe, p.candidate_k, p.rrf_k)


BASE: dict[str, Spec] = {
    "bm25": Spec(("bm25",), lambda c, ix: BM25Pipeline(ix["bm25"], c.docs)),
    "exact_dense": _dense("exact_dense", "exact"),
    "ann_hnsw": _dense("ann_hnsw", "hnsw"),
    "ann_ivf": _dense("ann_ivf", "ivf_flat"),
    "ann_ivfpq": _dense("ann_ivfpq", "ivfpq"),
    "hybrid": Spec(("hnsw", "bm25"), _hybrid),
    "partitioned": Spec(("partitions",), _partitioned),
}


def _rerank(name: str, first: str) -> Spec:
    base = BASE[first]

    def build(c: TierContext, ix: Indexes) -> Pipeline:
        return RerankPipeline.build(base.build(c, ix), c.reranker, c.docs, c.cfg.pipeline.candidate_k, name=name)

    return Spec(base.needs, build, first_stage=first)


SPECS: dict[str, Spec] = {
    **BASE,
    "dense_rerank": _rerank("dense_rerank", "ann_hnsw"),
    "hybrid_rerank": _rerank("hybrid_rerank", "hybrid"),
    "full": _rerank("full", "partitioned"),
}

# Ordered so shared indexes are freed as early as possible and the big builds come last.
PIPELINES = [
    "bm25", "exact_dense", "ann_hnsw", "hybrid", "dense_rerank", "hybrid_rerank",
    "ann_ivf", "ann_ivfpq", "partitioned", "full",
]


def last_use(names: Sequence[str]) -> dict[str, str]:
    """Index name -> the last pipeline (in run order) that needs it."""
    last: dict[str, str] = {}
    for name in names:
        for need in SPECS[name].needs:
            last[need] = name
    return last


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _timed(fn: Callable[[], Any], n: int) -> dict:
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1000)
    return latency_summary(ms)


def probe_constant_costs(ctx: TierContext, first_stage: Pipeline) -> dict:
    """Time the query embedding and an uncached rerank of real first-stage candidates."""
    k = ctx.cfg.pipeline.candidate_k
    queries = ctx.queries[:PROBE_QUERIES]
    inner = getattr(ctx.reranker, "inner", ctx.reranker)
    row_of = {str(d): i for i, d in enumerate(ctx.docs.ids)}
    rerank_ms = []
    for q in queries:
        ids = first_stage.search(q.as_query(), k).doc_ids
        texts = [ctx.docs.texts[row_of[d]] for d in ids]
        t0 = time.perf_counter()
        inner.score(q.text, ids, texts)
        rerank_ms.append((time.perf_counter() - t0) * 1000)
    it = iter(queries * 2)
    return {
        "n_queries": len(queries),
        "embed_query": _timed(lambda: ctx.encoder.encode_queries([next(it).text]), len(queries)),
        "rerank": {**latency_summary(rerank_ms), "n_candidates": k},
    }


def _evaluate(ctx: TierContext, name: str, pipeline: Pipeline, costs: Callable[[Pipeline], dict]) -> dict:
    spec, cfg = SPECS[name], ctx.cfg
    with faiss_threads(cfg.runtime.faiss_threads):
        out = run_pipeline(pipeline, ctx.queries, ctx.qrels, k=cfg.pipeline.candidate_k,
                           warmup=cfg.runtime.warmup_queries)
    out.pop("run")
    out = {**out, "n_docs": ctx.n, "indexes": list(spec.needs), **ctx.meta}
    if spec.first_stage is None:
        return out
    stages = {k: v for k, v in out["stages"].items() if k != "rerank"}
    out = {k: v for k, v in out.items() if k != "latency"}
    return {**out, "stages": stages, "first_stage": spec.first_stage,
            "rerank_latency": costs(pipeline.first_stage)["rerank"]}


def run_tier(ctx: TierContext, out_dir: Path, pipelines: Sequence[str], force: bool = False) -> list[str]:
    """Evaluate the given pipelines at one tier. Returns the names actually run."""
    unknown = [p for p in pipelines if p not in SPECS]
    if unknown:
        raise ValueError(f"unknown pipeline(s) {unknown}; choose from {PIPELINES}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in PIPELINES if p in pipelines and (force or not (out_dir / f"{p}.json").exists())]

    costs_path = out_dir / "constant_costs.json"
    cached_costs: dict = {} if force else _read_json(costs_path)

    def costs(first_stage: Pipeline) -> dict:
        if not cached_costs:
            cached_costs.update(probe_constant_costs(ctx, first_stage))
            _write_json(costs_path, cached_costs)
        return cached_costs

    comps, last = Components(ctx), last_use(todo)
    for name in todo:
        spec = SPECS[name]
        pipeline = spec.build(ctx, {n: comps.get(n) for n in spec.needs})
        t0 = time.perf_counter()
        out = _evaluate(ctx, name, pipeline, costs)
        _write_json(out_dir / f"{name}.json", out)
        _write_json(out_dir / "indexes.json", {**_read_json(out_dir / "indexes.json"), **comps.stats})
        log.info("n=%s %-14s ndcg@10 %.4f  recall@100 %.4f  (%.0fs)", f"{ctx.n:,}", name,
                 out["metrics"]["ndcg@10"], out["metrics"]["recall@100"], time.perf_counter() - t0)
        for index, user in last.items():
            if user == name:
                comps.release(index)
        del pipeline
        gc.collect()
    return todo


# ----------------------------------------------------------------------------- CLI


def _eval_queries(prepared: Any, encoder: Encoder, limit: int | None) -> tuple[tuple[EvalQuery, ...], dict]:
    q = prepared.eval_set.queries
    if limit:
        q = q.head(limit)
    vecs = encoder.encode_queries(q["text"].tolist())
    queries = tuple(EvalQuery(str(i), t, str(d), v) for i, t, d, v in zip(q["query_id"], q["text"], q["domain"], vecs))
    return queries, prepared.eval_set.qrels_dict()


def main() -> None:
    from needlestack.data.prepare import prepare
    from needlestack.embed.encoder import STEncoder
    from needlestack.embed.run import embedding_dir
    from needlestack.embed.sharded import load_embeddings
    from needlestack.experiments.checks import check_alignment, spot_check
    from needlestack.experiments.summary import format_table, summarize
    from needlestack.hardware import hardware_info
    from needlestack.rerank import build_reranker

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tiers", type=int, nargs="+", default=None)
    ap.add_argument("--pipelines", nargs="+", default=PIPELINES, choices=PIPELINES)
    ap.add_argument("--max-queries", type=int, default=None, help="evaluate only the first N queries (for a quick check)")
    ap.add_argument("--force", action="store_true", help="redo results that already exist")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results/tiers")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tiers = sorted(args.tiers or cfg.data.tiers)
    prepared = prepare(cfg)
    emb_dir = embedding_dir(cfg)
    ids = prepared.master["doc_id"].tolist()[: tiers[-1]]
    log.info("verified %d shards against the local doc order", check_alignment(emb_dir, ids))
    vectors = load_embeddings(emb_dir, tiers[-1])

    encoder = STEncoder(cfg.embedding)
    check = spot_check(encoder, prepared.docs(tiers[-1]), vectors)
    log.info("spot check: %s", check)
    queries, qrels = _eval_queries(prepared, encoder, args.max_queries)
    reranker = build_reranker(cfg.reranker, cache_dir=cfg.paths.cache_dir)

    tiers_dir = args.out_dir or cfg.paths.results_dir / "tiers"
    tiers_dir.mkdir(parents=True, exist_ok=True)
    _write_json(tiers_dir / "run_info.json", {
        "spot_check": check, "n_queries": len(queries),
        "embedding_model": cfg.embedding.model, "reranker_model": cfg.reranker.model,
        "config": json.loads(cfg.model_dump_json(exclude={"paths"})),
    })
    for n in tiers:
        ctx = TierContext(cfg, n, prepared.docs(n), vectors[:n], queries, qrels, encoder, reranker,
                          meta={"hardware": hardware_info()})
        run_tier(ctx, tiers_dir / f"n{n}", args.pipelines, force=args.force)
        gc.collect()

    rows = summarize(tiers_dir)
    _write_json(tiers_dir / "summary.json", rows)
    (tiers_dir / "summary.md").write_text(format_table(rows) + "\n")
    log.info("\n%s", format_table(rows))


if __name__ == "__main__":
    main()
