"""Resumable, append-only embedding cache.

Shards are aligned to absolute row positions, so embedding a 10K prefix and later the
1M corpus reuses every full shard. Each shard records a fingerprint of its ids; a shard
built for different docs is an error, a shorter shard for the same prefix is rebuilt."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from needlestack.config import EmbeddingConfig

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
EMPTY_DOC = "[empty document]"


class Encoder(Protocol):
    def encode_docs(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def fingerprint(ids: Sequence[str]) -> str:
    h = hashlib.sha1()
    for doc_id in ids:
        h.update(doc_id.encode())
        h.update(b"\0")
    return h.hexdigest()


def _shard_path(out_dir: Path, i: int) -> Path:
    return out_dir / f"shard_{i:05d}.npy"


def _read_manifest(out_dir: Path) -> dict:
    path = out_dir / MANIFEST
    return json.loads(path.read_text()) if path.exists() else {}


def _write_manifest(out_dir: Path, manifest: dict) -> None:
    tmp = out_dir / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, out_dir / MANIFEST)


def _init_manifest(out_dir: Path, cfg: EmbeddingConfig) -> dict:
    header = {"model": cfg.model, "dim": cfg.dim, "shard_size": cfg.shard_size}
    manifest = _read_manifest(out_dir)
    if not manifest:
        return {**header, "shards": {}}
    found = {k: manifest.get(k) for k in header}
    if found != header:
        raise ValueError(f"{out_dir} was built with {found}, config says {header}. Use a different directory.")
    return manifest


def _shard_is_current(entry: dict | None, shard_ids: Sequence[str], path: Path) -> bool:
    if entry is None or not path.exists():
        return False
    if entry["n"] == len(shard_ids) and entry["sha1"] == fingerprint(shard_ids):
        return True
    if entry["n"] < len(shard_ids) and entry["sha1"] == fingerprint(shard_ids[: entry["n"]]):
        return False  # same docs, corpus grew past this partial shard
    raise ValueError(
        f"{path} holds embeddings for a different corpus or model. Delete the directory to re-embed."
    )


def embed_corpus(
    ids: Sequence[str],
    texts: Sequence[str],
    out_dir: Path,
    encoder: Encoder,
    cfg: EmbeddingConfig,
) -> np.ndarray:
    if len(ids) != len(texts):
        raise ValueError(f"{len(ids)} ids but {len(texts)} texts")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = _init_manifest(out_dir, cfg)
    size = cfg.shard_size
    n_shards = (len(ids) + size - 1) // size

    todo = []
    for i in range(n_shards):
        start, end = i * size, min((i + 1) * size, len(ids))
        if not _shard_is_current(manifest["shards"].get(str(i)), ids[start:end], _shard_path(out_dir, i)):
            todo.append((i, start, end))
    if n_shards - len(todo):
        log.info("reusing %d/%d shards from %s", n_shards - len(todo), n_shards, out_dir)

    done_docs, done_secs = 0, 0.0
    for i, start, end in todo:
        batch = [t.strip() or EMPTY_DOC for t in texts[start:end]]
        t0 = time.perf_counter()
        vecs = encoder.encode_docs(batch).astype(np.float32)
        secs = time.perf_counter() - t0
        if vecs.shape != (end - start, cfg.dim):
            raise ValueError(f"shard {i}: got shape {vecs.shape}, want {(end - start, cfg.dim)}")
        path = _shard_path(out_dir, i)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vecs)
        os.replace(tmp, path)
        manifest["shards"][str(i)] = {"n": end - start, "sha1": fingerprint(ids[start:end])}
        _write_manifest(out_dir, manifest)
        done_docs += end - start
        done_secs += secs
        log.info(
            "shard %d/%d  %d docs  %.1f docs/s  (run avg %.1f docs/s)",
            i + 1, n_shards, end - start, (end - start) / secs, done_docs / done_secs,
        )
    return load_embeddings(out_dir, len(ids))


def load_embeddings(out_dir: Path, n: int | None = None, mmap: bool = False) -> np.ndarray:
    manifest = _read_manifest(out_dir)
    if not manifest:
        raise FileNotFoundError(f"no embeddings at {out_dir}")
    shards = manifest["shards"]
    parts, rows, i = [], 0, 0
    mode = "r" if mmap else None
    target = n if n is not None else sum(s["n"] for s in shards.values())
    while rows < target:
        entry = shards.get(str(i))
        path = _shard_path(out_dir, i)
        if entry is None or not path.exists():
            raise FileNotFoundError(f"{out_dir}: shard {i} missing, have {rows} of {target} rows")
        arr = np.load(path, mmap_mode=mode)
        take = min(len(arr), target - rows)
        parts.append(arr[:take])
        rows += take
        i += 1
    if not parts:
        return np.empty((0, manifest["dim"]), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(parts))
