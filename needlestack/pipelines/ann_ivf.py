from __future__ import annotations

import numpy as np

from needlestack.config import IVFConfig
from needlestack.embed.sharded import Encoder
from needlestack.index.ann import build_ivf_flat, build_ivfpq
from needlestack.pipelines.base import DocStore
from needlestack.pipelines.dense import DensePipeline


def build_flat(encoder: Encoder, vectors: np.ndarray, docs: DocStore, cfg: IVFConfig, seed: int) -> DensePipeline:
    index = build_ivf_flat(vectors, cfg.nlist_for(len(vectors)), cfg.nprobe, cfg.train_size, seed)
    return DensePipeline("ann_ivf", encoder, index, docs)


def build_pq(encoder: Encoder, vectors: np.ndarray, docs: DocStore, cfg: IVFConfig, seed: int) -> DensePipeline:
    index = build_ivfpq(
        vectors, cfg.nlist_for(len(vectors)), cfg.nprobe, cfg.pq_m, cfg.pq_nbits, cfg.train_size, seed
    )
    return DensePipeline("ann_ivfpq", encoder, index, docs)
