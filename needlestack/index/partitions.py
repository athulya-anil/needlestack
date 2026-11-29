from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norms == 0, 1, norms)).astype(np.float32)


@dataclass(frozen=True)
class Partitioning:
    """Each doc row belongs to exactly one partition; queries are routed to the
    partitions whose centroids are most similar."""

    strategy: str
    names: tuple[str, ...]
    labels: np.ndarray  # (n_docs,) partition id per row
    centroids: np.ndarray  # (n_partitions, dim), normalized

    @property
    def n_partitions(self) -> int:
        return len(self.names)

    def members(self, p: int) -> np.ndarray:
        return np.flatnonzero(self.labels == p)

    def sizes(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=self.n_partitions)

    def route(self, queries: np.ndarray, n_probe: int) -> np.ndarray:
        if not 1 <= n_probe <= self.n_partitions:
            raise ValueError(f"n_probe must be in [1, {self.n_partitions}], got {n_probe}")
        q = np.atleast_2d(queries).astype(np.float32)
        sims = q @ self.centroids.T
        return np.argsort(-sims, axis=1, kind="stable")[:, :n_probe]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, strategy=self.strategy, names=np.array(self.names), labels=self.labels, centroids=self.centroids)

    @classmethod
    def load(cls, path: Path) -> "Partitioning":
        z = np.load(path, allow_pickle=False)
        return cls(str(z["strategy"]), tuple(z["names"].tolist()), z["labels"], z["centroids"])


def _centroids(vectors: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    sums = np.zeros((n, vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, vectors)
    return _normalize(sums)


def domain_partitions(domains: Sequence[str], vectors: np.ndarray) -> Partitioning:
    names, labels = np.unique(np.asarray(domains), return_inverse=True)
    labels = labels.astype(np.int32)
    return Partitioning("domain", tuple(names.tolist()), labels, _centroids(vectors, labels, len(names)))


def kmeans_partitions(vectors: np.ndarray, n_partitions: int, train_size: int, niter: int, seed: int) -> Partitioning:
    if n_partitions > len(vectors):
        raise ValueError(f"{n_partitions} partitions for {len(vectors)} docs")
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(vectors), min(train_size, len(vectors)), replace=False)
    km = faiss.Kmeans(vectors.shape[1], n_partitions, niter=niter, seed=seed, spherical=True, verbose=False)
    km.train(np.ascontiguousarray(vectors[np.sort(rows)], dtype=np.float32))
    _, assign = km.index.search(np.ascontiguousarray(vectors, dtype=np.float32), 1)
    labels = assign[:, 0].astype(np.int32)
    names = tuple(f"cluster_{i}" for i in range(n_partitions))
    return Partitioning("kmeans", names, labels, _normalize(km.centroids))
