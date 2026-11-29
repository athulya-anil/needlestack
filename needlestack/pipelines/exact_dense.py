from __future__ import annotations

import numpy as np

from needlestack.embed.sharded import Encoder
from needlestack.index.exact import ExactIndex
from needlestack.pipelines.base import DocStore
from needlestack.pipelines.dense import DensePipeline


def build(encoder: Encoder, vectors: np.ndarray, docs: DocStore) -> DensePipeline:
    return DensePipeline("exact_dense", encoder, ExactIndex(vectors), docs)
