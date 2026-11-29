"""TPU (XLA) bi-encoder with static shapes.

XLA compiles one graph per input shape. sentence-transformers pads each batch to its
longest text, so every batch would trigger a fresh compile. Here each text goes to a
fixed length bucket and every batch is padded to the full batch size, which caps the
number of compiled graphs at len(BUCKETS)."""

from __future__ import annotations

import bisect
import logging
from typing import Callable, Sequence

import numpy as np

from needlestack.config import EmbeddingConfig

log = logging.getLogger(__name__)

BUCKETS: tuple[int, ...] = (64, 128, 256, 512)

RunBatch = Callable[[list[int], int], np.ndarray]


def bucket_for(n_tokens: int, buckets: Sequence[int]) -> int:
    """Smallest bucket that holds n_tokens; overlong inputs are truncated to the largest."""
    pos = bisect.bisect_left(buckets, n_tokens)
    return buckets[min(pos, len(buckets) - 1)]


def plan_batches(lengths: Sequence[int], batch_size: int, buckets: Sequence[int]) -> list[tuple[int, list[int]]]:
    """Group row indices by bucket, then chunk each bucket into batches of at most batch_size."""
    by_bucket: dict[int, list[int]] = {b: [] for b in buckets}
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        by_bucket[bucket_for(lengths[i], buckets)].append(i)
    return [
        (bucket, rows[start : start + batch_size])
        for bucket, rows in by_bucket.items()
        for start in range(0, len(rows), batch_size)
    ]


def encode_planned(
    lengths: Sequence[int],
    batch_size: int,
    buckets: Sequence[int],
    run_batch: RunBatch,
    dim: int | None = None,
) -> np.ndarray:
    """Run run_batch over the plan and return rows in input order."""
    if not lengths:
        return np.empty((0, dim or 0), dtype=np.float32)
    parts: list[tuple[list[int], np.ndarray]] = []
    for bucket, indices in plan_batches(lengths, batch_size, buckets):
        vecs = run_batch(indices, bucket)
        if len(vecs) != len(indices):
            raise ValueError(f"bucket {bucket}: run_batch returned {len(vecs)} rows for {len(indices)} inputs")
        parts.append((indices, vecs))
    out = np.empty((len(lengths), parts[0][1].shape[1]), dtype=np.float32)
    for indices, vecs in parts:
        out[indices] = vecs
    return out


def _xla_device():  # pragma: no cover - needs a TPU
    import torch_xla

    if hasattr(torch_xla, "device"):
        return torch_xla.device()
    import torch_xla.core.xla_model as xm

    return xm.xla_device()


class XLAEncoder:  # pragma: no cover - needs a TPU; logic lives in the tested helpers above
    """Same contract as STEncoder (L2-normalized float32), run on a TPU core."""

    device = "xla"

    def __init__(self, cfg: EmbeddingConfig) -> None:
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.buckets = tuple(b for b in BUCKETS if b < cfg.max_seq_length) + (cfg.max_seq_length,)
        self._device = _xla_device()
        self.model = SentenceTransformer(cfg.model, device="cpu").to(self._device).eval()
        self.tokenizer = self.model.tokenizer
        log.info("loaded %s on %s, buckets %s", cfg.model, self._device, self.buckets)

    def _run_batch(self, texts: list[str], bucket: int) -> np.ndarray:
        import torch

        n_real = len(texts)
        padded = texts + [texts[0]] * (self.cfg.batch_size - n_real)  # full batch keeps the shape static
        features = self.tokenizer(
            padded, padding="max_length", truncation=True, max_length=bucket, return_tensors="pt"
        )
        features = {k: v.to(self._device) for k, v in features.items()}
        with torch.no_grad():
            emb = self.model(features)["sentence_embedding"]
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy()[:n_real].astype(np.float32)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        token_ids = self.tokenizer(texts, truncation=True, max_length=self.cfg.max_seq_length)["input_ids"]
        lengths = [len(ids) for ids in token_ids]
        return encode_planned(
            lengths,
            self.cfg.batch_size,
            self.buckets,
            lambda idx, bucket: self._run_batch([texts[i] for i in idx], bucket),
            dim=self.cfg.dim,
        )

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.cfg.query_prefix + t for t in texts])
