"""
Polished version of the cross-encoder rerank built in 5-rerank.py.
6-evaluate.py imports from here so the eval script can focus on the metric.

Uses local BAAI/bge-reranker-v2-m3 behind needlestack's pluggable Reranker
interface.
"""

from functools import lru_cache
import pandas as pd
from needlestack.rerank import Reranker, build_reranker, rerank
from utils.fusion import hybrid_candidates
from utils.retrievers import CFG, ROOT, BM25Retriever, DenseRetriever


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return build_reranker(CFG.reranker, cache_dir=ROOT / "cache")


def rerank_candidates(
    query: str,
    candidate_ids: list[str],
    corpus_by_id: pd.DataFrame,
    k: int = 10,
) -> list[tuple[str, float]]:
    documents = [corpus_by_id.loc[d, "text"] for d in candidate_ids]
    return rerank(get_reranker(), query, candidate_ids, documents, k=k)


def search_reranked(
    query: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    corpus_by_id: pd.DataFrame,
    k: int = 10,
    candidate_k: int = 50,
) -> list[tuple[str, float]]:
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    candidate_ids = [doc_id for doc_id, _ in candidates]
    return rerank_candidates(query, candidate_ids, corpus_by_id, k=k)
