from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from needlestack.config import RerankerConfig
from needlestack.hardware import pick_device

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, cfg: RerankerConfig) -> None:
        from sentence_transformers import CrossEncoder

        self.cfg = cfg
        self.name = cfg.model
        self.device = pick_device(cfg.device)
        self.model = CrossEncoder(cfg.model, max_length=cfg.max_length, device=self.device)
        if cfg.fp16 and self.device == "cuda":
            self.model.model.half()
        log.info("loaded reranker %s on %s", cfg.model, self.device)

    def score(self, query: str, doc_ids: Sequence[str], doc_texts: Sequence[str]) -> np.ndarray:
        if not doc_texts:
            return np.empty(0, dtype=np.float32)
        pairs = [(query, t) for t in doc_texts]
        out = self.model.predict(pairs, batch_size=self.cfg.batch_size, show_progress_bar=False)
        return np.asarray(out, dtype=np.float32)
