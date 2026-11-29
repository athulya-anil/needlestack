"""Guards against evaluating with embeddings that don't belong to the docs.

The shards were embedded on another machine, so before any experiment we check that
(1) every shard's doc-id fingerprint matches the local doc order, and (2) re-embedding a
random sample of docs locally reproduces the stored vectors."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from needlestack.embed.sharded import EMPTY_DOC, MANIFEST, Encoder, fingerprint
from needlestack.pipelines.base import DocStore

log = logging.getLogger(__name__)

MIN_COSINE = 0.99


def check_alignment(emb_dir: Path, ids: Sequence[str]) -> int:
    """Raise if the embedded shards don't hold exactly these docs, in this order.

    A trailing shard that `ids` only partly covers can't be hashed against the manifest,
    so pass the ids of the whole embedded range to verify every row. Returns the number of
    shards verified."""
    path = Path(emb_dir) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"no embeddings manifest at {path}")
    manifest = json.loads(path.read_text())
    size, shards = manifest["shard_size"], manifest["shards"]
    n_embedded = sum(s["n"] for s in shards.values())
    if len(ids) > n_embedded:
        raise ValueError(f"{len(ids):,} docs requested but only {n_embedded:,} rows embedded in {emb_dir}")

    verified = 0
    for i, start in enumerate(range(0, len(ids), size)):
        part = list(ids[start : start + size])
        entry = shards.get(str(i))
        if entry is None:
            raise ValueError(f"shard {i} missing from {path}")
        if len(part) < entry["n"]:
            log.info("shard %d only partly used (%d of %d rows), not hashed", i, len(part), entry["n"])
            continue
        if entry["sha1"] != fingerprint(part):
            raise ValueError(f"shard {i} was embedded for different docs than rows {start}-{start + len(part) - 1}")
        verified += 1
    return verified


def spot_check(encoder: Encoder, docs: DocStore, vectors: np.ndarray, n: int = 64, seed: int = 0) -> dict:
    """Re-embed n random docs and compare with the stored vectors."""
    if len(vectors) != len(docs):
        raise ValueError(f"{len(vectors)} vectors for {len(docs)} docs")
    rows = np.sort(np.random.default_rng(seed).choice(len(docs), min(n, len(docs)), replace=False))
    texts = [docs.texts[r].strip() or EMPTY_DOC for r in rows]
    fresh = np.asarray(encoder.encode_docs(texts), dtype=np.float32)
    cos = (fresh * np.asarray(vectors[rows], dtype=np.float32)).sum(axis=1)
    stats = {"n": int(len(rows)), "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())}
    if stats["min_cosine"] < MIN_COSINE:
        raise ValueError(f"stored vectors don't match the docs: min cosine {stats['min_cosine']:.4f} < {MIN_COSINE}")
    return stats
