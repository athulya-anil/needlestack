from __future__ import annotations

from dataclasses import dataclass

from needlestack.pipelines.base import DocStore, Hit, Pipeline, Query, SearchResult, StageTimer, as_query
from needlestack.rerank import Reranker, rerank


@dataclass(frozen=True)
class RerankPipeline:
    """first_stage -> top candidate_k -> cross-encoder -> top k.

    With the partitioned first stage this is the full Needlestack pipeline."""

    first_stage: Pipeline
    reranker: Reranker
    docs: DocStore
    candidate_k: int
    row_of: dict[str, int]
    name: str = "full"

    @classmethod
    def build(cls, first_stage: Pipeline, reranker: Reranker, docs: DocStore, candidate_k: int,
              name: str = "full") -> "RerankPipeline":
        row_of = {str(d): i for i, d in enumerate(docs.ids)}
        return cls(first_stage, reranker, docs, candidate_k, row_of, name)

    def search(self, query: str | Query, k: int) -> SearchResult:
        q = as_query(query)
        first = self.first_stage.search(q, self.candidate_k)
        candidates = first.hits
        timer = StageTimer()
        with timer.stage("rerank", len(candidates)) as s:
            ids = [h.doc_id for h in candidates]
            texts = [self.docs.texts[self.row_of[d]] for d in ids]
            ranked = rerank(self.reranker, q.text, ids, texts, k)
            s["n_out"] = len(ranked)
        return SearchResult(
            tuple(Hit(d, sc) for d, sc in ranked),
            first.stages + tuple(timer.stages),
            reranker_in=candidates,
        )
