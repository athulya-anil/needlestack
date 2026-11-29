"""Indexes built once per tier and shared by the pipelines that need them."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import faiss

from needlestack.config import Config
from needlestack.index.ann import build_hnsw, build_ivf_flat, build_ivfpq
from needlestack.index.bm25 import BM25Index
from needlestack.index.exact import ExactIndex
from needlestack.index.partitions import Partitioning, kmeans_partitions
from needlestack.pipelines.partitioned import Shard, build_shards


@dataclass(frozen=True)
class PartitionSet:
    partitioning: Partitioning
    shards: tuple[Shard, ...]

    def memory_bytes(self) -> int:
        return int(sum(s.dense.memory_bytes() + s.bm25.memory_bytes() for s in self.shards))


def _bm25(cfg: Config, texts: Any) -> BM25Index:
    b = cfg.bm25
    return BM25Index.build(texts, k1=b.k1, b=b.b, method=b.method, stemmer=b.stemmer,
                           stopwords=b.stopwords, n_threads=b.n_threads)


def _hnsw(cfg: Config, vectors: Any) -> Any:
    return build_hnsw(vectors, cfg.hnsw.m, cfg.hnsw.ef_construction, cfg.hnsw.ef_search)


def _partitions(ctx: Any) -> PartitionSet:
    cfg, p = ctx.cfg, ctx.cfg.partitions
    partitioning = kmeans_partitions(ctx.vectors, p.n_partitions, p.kmeans_train_size, p.kmeans_niter, cfg.seed)
    shards = build_shards(ctx.vectors, ctx.docs.texts, partitioning,
                          lambda v: _hnsw(cfg, v), lambda t: _bm25(cfg, t), p.min_ann_size)
    return PartitionSet(partitioning, shards)


def _ivf(ctx: Any) -> Any:
    v, c = ctx.vectors, ctx.cfg.ivf
    return build_ivf_flat(v, c.nlist_for(len(v)), c.nprobe, c.train_size, ctx.cfg.seed)


def _ivfpq(ctx: Any) -> Any:
    v, c = ctx.vectors, ctx.cfg.ivf
    return build_ivfpq(v, c.nlist_for(len(v)), c.nprobe, c.pq_m, c.pq_nbits, c.train_size, ctx.cfg.seed)


BUILDERS: dict[str, Callable[[Any], Any]] = {
    "bm25": lambda ctx: _bm25(ctx.cfg, ctx.docs.texts),
    "exact": lambda ctx: ExactIndex(ctx.vectors),
    "hnsw": lambda ctx: _hnsw(ctx.cfg, ctx.vectors),
    "ivf_flat": _ivf,
    "ivfpq": _ivfpq,
    "partitions": _partitions,
}


@contextmanager
def faiss_threads(n: int) -> Iterator[None]:
    """Builds use every core; searches run single-threaded so latencies are comparable."""
    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(n)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(before)


class Components:
    """Lazily builds each index once, records build time and size, frees it on request."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._built: dict[str, Any] = {}
        self.stats: dict[str, dict] = {}

    def get(self, name: str) -> Any:
        if name not in self._built:
            if name not in BUILDERS:
                raise ValueError(f"unknown index {name!r}")
            with faiss_threads(os.cpu_count() or 1):
                t0 = time.perf_counter()
                obj = BUILDERS[name](self._ctx)
                secs = time.perf_counter() - t0
            self._built[name] = obj
            self.stats[name] = {"build_seconds": round(secs, 3), "memory_bytes": int(obj.memory_bytes())}
        return self._built[name]

    def release(self, name: str) -> None:
        self._built.pop(name, None)
