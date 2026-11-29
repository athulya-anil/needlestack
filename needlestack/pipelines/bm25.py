from __future__ import annotations

from dataclasses import dataclass

from needlestack.index.bm25 import BM25Index
from needlestack.pipelines.base import DocStore, Query, SearchResult, StageTimer, as_query


@dataclass(frozen=True)
class BM25Pipeline:
    index: BM25Index
    docs: DocStore
    name: str = "bm25"

    def search(self, query: str | Query, k: int) -> SearchResult:
        q = as_query(query)
        timer = StageTimer()
        with timer.stage("bm25", len(self.index)) as s:
            scores, rows = self.index.search([q.text], k)
            hits = self.docs.hits(rows[0], scores[0])
            s["n_out"] = len(hits)
        return SearchResult(tuple(hits), tuple(timer.stages))
