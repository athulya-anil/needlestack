from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from needlestack.config import EmbeddingConfig
from needlestack.hardware import pick_device

log = logging.getLogger(__name__)


class STEncoder:
    """sentence-transformers bi-encoder. Outputs are L2-normalized."""

    def __init__(self, cfg: EmbeddingConfig) -> None:
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.model = SentenceTransformer(cfg.model, device=self.device)
        self.model.max_seq_length = cfg.max_seq_length
        log.info("loaded %s on %s", cfg.model, self.device)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            list(texts),
            batch_size=self.cfg.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.cfg.query_prefix + t for t in texts])
