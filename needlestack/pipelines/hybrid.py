from __future__ import annotations

from dataclasses import dataclass

from needlestack.embed.sharded import Encoder
from needlestack.index.base import VectorIndex
from needlestack.index.bm25 import BM25Index
from needlestack.pipelines.base import DocStore, Hit, Query, SearchResult, StageTimer, as_query
from needlestack.pipelines.dense import query_vector
from needlestack.pipelines.fusion import reciprocal_rank_fusion


@dataclass(frozen=True)
class HybridPipeline:
    """Dense ANN and BM25 each return candidate_k docs; RRF fuses them."""

    encoder: Encoder
    dense: VectorIndex
    bm25: BM25Index
    docs: DocStore
    candidate_k: int
    rrf_k: int
    name: str = "hybrid"

    def search(self, query: str | Query, k: int) -> SearchResult:
        q = as_query(query)
        timer = StageTimer()
        vec = query_vector(q, self.encoder, timer)
        n = len(self.docs)

        with timer.stage(f"dense:{self.dense.name}", n) as s:
            scores, rows = self.dense.search(vec, self.candidate_k)
            dense_ids = [h.doc_id for h in self.docs.hits(rows[0], scores[0])]
            s["n_out"] = len(dense_ids)

        with timer.stage("bm25", n) as s:
            scores, rows = self.bm25.search([q.text], self.candidate_k)
            bm25_ids = [h.doc_id for h in self.docs.hits(rows[0], scores[0])]
            s["n_out"] = len(bm25_ids)

        with timer.stage("rrf", len(set(dense_ids) | set(bm25_ids))) as s:
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=self.rrf_k)[:k]
            s["n_out"] = len(fused)

        return SearchResult(tuple(Hit(d, sc) for d, sc in fused), tuple(timer.stages))
