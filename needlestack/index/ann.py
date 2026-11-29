"""FAISS indexes behind the VectorIndex interface. All use inner product on normalized
vectors, so scores are cosine similarities (approximate for PQ/SQ)."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from needlestack.index.base import as_queries

IP = faiss.METRIC_INNER_PRODUCT


@dataclass(frozen=True)
class FaissIndex:
    index: Any
    name: str
    kind: str  # "hnsw", "ivf" or "flat"
    params: dict = field(default_factory=dict)

    def with_params(self, **params: Any) -> "FaissIndex":
        return replace(self, params={**self.params, **params})

    def _search_params(self, sel: Any) -> Any:
        if self.kind == "hnsw":
            return faiss.SearchParametersHNSW(efSearch=self.params.get("ef_search", 64), sel=sel)
        if self.kind == "ivf":
            return faiss.SearchParametersIVF(nprobe=self.params.get("nprobe", 16), sel=sel)
        return faiss.SearchParameters(sel=sel) if sel is not None else None

    def search(self, queries: np.ndarray, k: int, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = as_queries(queries)
        sel = None
        if allowed is not None:
            allowed = np.ascontiguousarray(allowed, dtype=np.int64)
            sel = faiss.IDSelectorBatch(allowed.size, faiss.swig_ptr(allowed))
        scores, rows = self.index.search(q, k, params=self._search_params(sel))
        return scores, rows.astype(np.int64)

    def memory_bytes(self) -> int:
        fd, path = tempfile.mkstemp(suffix=".faiss")
        os.close(fd)
        try:
            faiss.write_index(self.index, path)
            return os.path.getsize(path)
        finally:
            os.remove(path)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    def __len__(self) -> int:
        return int(self.index.ntotal)


def _train_sample(vectors: np.ndarray, size: int, seed: int) -> np.ndarray:
    if len(vectors) <= size:
        return np.ascontiguousarray(vectors, dtype=np.float32)
    rows = np.sort(np.random.default_rng(seed).choice(len(vectors), size, replace=False))
    return np.ascontiguousarray(vectors[rows], dtype=np.float32)


def _add(index: Any, vectors: np.ndarray, chunk: int = 100_000) -> None:
    for start in range(0, len(vectors), chunk):
        index.add(np.ascontiguousarray(vectors[start : start + chunk], dtype=np.float32))


def build_hnsw(vectors: np.ndarray, m: int, ef_construction: int, ef_search: int, sq8: bool = False) -> FaissIndex:
    d = vectors.shape[1]
    if sq8:
        index = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, m, IP)
        index.train(np.ascontiguousarray(vectors, dtype=np.float32))
    else:
        index = faiss.IndexHNSWFlat(d, m, IP)
    index.hnsw.efConstruction = ef_construction
    _add(index, vectors)
    name = f"hnsw{'_sq8' if sq8 else ''}(M={m},efC={ef_construction})"
    return FaissIndex(index, name, "hnsw", {"ef_search": ef_search})


def _ivf_quantizer(d: int) -> Any:
    return faiss.IndexFlatIP(d)


def build_ivf_flat(vectors: np.ndarray, nlist: int, nprobe: int, train_size: int, seed: int) -> FaissIndex:
    d = vectors.shape[1]
    quantizer = _ivf_quantizer(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, IP)
    index.cp.seed = seed
    index.train(_train_sample(vectors, train_size, seed))
    _add(index, vectors)
    index._quantizer = quantizer  # keep the python ref alive
    return FaissIndex(index, f"ivf_flat(nlist={nlist})", "ivf", {"nprobe": nprobe})


def build_ivfpq(
    vectors: np.ndarray, nlist: int, nprobe: int, pq_m: int, nbits: int, train_size: int, seed: int
) -> FaissIndex:
    d = vectors.shape[1]
    if d % pq_m:
        raise ValueError(f"PQ m={pq_m} must divide dim={d}")
    quantizer = _ivf_quantizer(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, pq_m, nbits, IP)
    index.cp.seed = seed
    index.train(_train_sample(vectors, train_size, seed))
    _add(index, vectors)
    index._quantizer = quantizer
    return FaissIndex(index, f"ivfpq(nlist={nlist},m={pq_m},nbits={nbits})", "ivf", {"nprobe": nprobe})


def build_flat_sq8(vectors: np.ndarray) -> FaissIndex:
    index = faiss.IndexScalarQuantizer(vectors.shape[1], faiss.ScalarQuantizer.QT_8bit, IP)
    index.train(np.ascontiguousarray(vectors, dtype=np.float32))
    _add(index, vectors)
    return FaissIndex(index, "flat_sq8", "flat")


def build_flat(vectors: np.ndarray) -> FaissIndex:
    index = faiss.IndexFlatIP(vectors.shape[1])
    _add(index, vectors)
    return FaissIndex(index, "flat_faiss", "flat")


def load_index(path: Path, name: str, kind: str, params: dict) -> FaissIndex:
    return FaissIndex(faiss.read_index(str(path)), name, kind, params)
