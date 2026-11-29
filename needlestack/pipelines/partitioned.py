from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from needlestack.embed.sharded import Encoder
from needlestack.index.base import VectorIndex
from needlestack.index.bm25 import BM25Index
from needlestack.index.exact import ExactIndex
from needlestack.index.partitions import Partitioning
from needlestack.pipelines.base import DocStore, Hit, Query, SearchResult, StageTimer, as_query
from needlestack.pipelines.dense import query_vector
from needlestack.pipelines.fusion import reciprocal_rank_fusion

DenseBuilder = Callable[[np.ndarray], VectorIndex]
BM25Builder = Callable[[Sequence[str]], BM25Index]


@dataclass(frozen=True)
class Shard:
    rows: np.ndarray  # global row ids, in local order
    dense: VectorIndex
    bm25: BM25Index


def build_shards(
    vectors: np.ndarray,
    texts: Sequence[str],
    partitioning: Partitioning,
    dense_builder: DenseBuilder,
    bm25_builder: BM25Builder,
    min_ann_size: int,
) -> tuple[Shard, ...]:
    shards = []
    for p in range(partitioning.n_partitions):
        rows = partitioning.members(p)
        sub = vectors[rows]
        dense = dense_builder(sub) if len(rows) >= min_ann_size else ExactIndex(sub)
        shards.append(Shard(rows, dense, bm25_builder([texts[r] for r in rows])))
    return tuple(shards)


def _merge_by_score(per_shard: list[tuple[np.ndarray, np.ndarray]], limit: int) -> np.ndarray:
    """Merge (scores, global_rows) lists from several shards; return the top `limit` rows."""
    scores = np.concatenate([s for s, _ in per_shard]) if per_shard else np.empty(0)
    rows = np.concatenate([r for _, r in per_shard]) if per_shard else np.empty(0, np.int64)
    keep = rows >= 0
    scores, rows = scores[keep], rows[keep]
    order = np.argsort(-scores, kind="stable")[:limit]
    return rows[order]


def _to_global(shard: Shard, scores: np.ndarray, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    glob = np.where(local >= 0, shard.rows[np.clip(local, 0, None)], -1)
    return scores, glob


@dataclass(frozen=True)
class PartitionedPipeline:
    """Route the query to the n_probe nearest partitions, run hybrid search only inside them.

    BM25 scores from different shards use per-shard IDF, so the lexical merge across
    shards is approximate."""

    encoder: Encoder
    partitioning: Partitioning
    shards: tuple[Shard, ...]
    docs: DocStore
    n_probe: int
    candidate_k: int
    rrf_k: int
    name: str = "partitioned"

    def with_n_probe(self, n_probe: int) -> "PartitionedPipeline":
        return PartitionedPipeline(
            self.encoder, self.partitioning, self.shards, self.docs, n_probe, self.candidate_k, self.rrf_k, self.name
        )

    def search(self, query: str | Query, k: int) -> SearchResult:
        q = as_query(query)
        timer = StageTimer()
        vec = query_vector(q, self.encoder, timer)

        with timer.stage("route", self.partitioning.n_partitions) as s:
            routed = self.partitioning.route(vec, self.n_probe)[0].tolist()
            s["n_out"] = len(routed)
        n_searched = int(sum(len(self.shards[p].rows) for p in routed))

        with timer.stage("dense", n_searched) as s:
            parts = [_to_global(self.shards[p], *(a[0] for a in self.shards[p].dense.search(vec, self.candidate_k)))
                     for p in routed]
            dense_ids = [str(self.docs.ids[r]) for r in _merge_by_score(parts, self.candidate_k)]
            s["n_out"] = len(dense_ids)

        with timer.stage("bm25", n_searched) as s:
            parts = [_to_global(self.shards[p], *(a[0] for a in self.shards[p].bm25.search([q.text], self.candidate_k)))
                     for p in routed]
            bm25_ids = [str(self.docs.ids[r]) for r in _merge_by_score(parts, self.candidate_k)]
            s["n_out"] = len(bm25_ids)

        with timer.stage("rrf", len(set(dense_ids) | set(bm25_ids))) as s:
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=self.rrf_k)[:k]
            s["n_out"] = len(fused)

        return SearchResult(tuple(Hit(d, sc) for d, sc in fused), tuple(timer.stages))
