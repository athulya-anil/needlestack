from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from needlestack.embed.sharded import Encoder
from needlestack.index.base import VectorIndex
from needlestack.pipelines.base import DocStore, Query, SearchResult, StageTimer, as_query


def query_vector(query: Query, encoder: Encoder, timer: StageTimer) -> np.ndarray:
    if query.vector is not None:
        return np.asarray(query.vector, dtype=np.float32)
    with timer.stage("embed_query", 1) as s:
        vec = encoder.encode_queries([query.text])[0]
        s["n_out"] = 1
    return vec


@dataclass(frozen=True)
class DensePipeline:
    """Embed the query, search one vector index. Exact, HNSW, IVF and IVF-PQ differ only in the index."""

    name: str
    encoder: Encoder
    index: VectorIndex
    docs: DocStore

    def search(self, query: str | Query, k: int) -> SearchResult:
        q = as_query(query)
        timer = StageTimer()
        vec = query_vector(q, self.encoder, timer)
        with timer.stage(f"dense:{self.index.name}", len(self.index)) as s:
            scores, rows = self.index.search(vec, k)
            hits = self.docs.hits(rows[0], scores[0])
            s["n_out"] = len(hits)
        return SearchResult(tuple(hits), tuple(timer.stages))
