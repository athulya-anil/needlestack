from __future__ import annotations

from pathlib import Path

from needlestack.config import RerankerConfig
from needlestack.rerank.base import Reranker, rerank
from needlestack.rerank.cache import CachedReranker

__all__ = ["Reranker", "rerank", "build_reranker"]


def build_reranker(cfg: RerankerConfig, cache_dir: Path | None = None, cached: bool | None = None) -> Reranker:
    if cfg.kind == "cross_encoder":
        from needlestack.rerank.cross_encoder import CrossEncoderReranker

        inner: Reranker = CrossEncoderReranker(cfg)
    else:
        raise ValueError(f"unknown reranker kind: {cfg.kind!r}")

    use_cache = cfg.use_cache if cached is None else cached
    if use_cache:
        if cache_dir is None:
            raise ValueError("cache_dir is required when the rerank cache is on")
        return CachedReranker(inner, cache_dir / "rerank_scores.sqlite")
    return inner
