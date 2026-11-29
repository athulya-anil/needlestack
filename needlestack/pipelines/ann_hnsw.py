from __future__ import annotations

import numpy as np

from needlestack.config import HNSWConfig
from needlestack.embed.sharded import Encoder
from needlestack.index.ann import build_hnsw
from needlestack.pipelines.base import DocStore
from needlestack.pipelines.dense import DensePipeline


def build(encoder: Encoder, vectors: np.ndarray, docs: DocStore, cfg: HNSWConfig) -> DensePipeline:
    index = build_hnsw(vectors, cfg.m, cfg.ef_construction, cfg.ef_search)
    return DensePipeline("ann_hnsw", encoder, index, docs)
