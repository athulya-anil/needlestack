from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float


@dataclass(frozen=True)
class StageStats:
    name: str
    n_in: int
    n_out: int
    latency_ms: float


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    stages: tuple[StageStats, ...]
    reranker_in: tuple[Hit, ...] = ()  # what the reranker was given, for the demo

    @property
    def doc_ids(self) -> list[str]:
        return [h.doc_id for h in self.hits]

    @property
    def latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.stages)


@dataclass(frozen=True)
class Query:
    """A query, optionally with its embedding precomputed (then no embed stage is recorded)."""

    text: str
    vector: np.ndarray | None = None


class Pipeline(Protocol):
    name: str

    def search(self, query: str | Query, k: int) -> SearchResult: ...


@dataclass(frozen=True)
class DocStore:
    ids: np.ndarray  # str, one per row
    texts: Sequence[str]
    domains: np.ndarray

    def __post_init__(self) -> None:
        if not (len(self.ids) == len(self.texts) == len(self.domains)):
            raise ValueError("ids, texts and domains must have the same length")

    def __len__(self) -> int:
        return len(self.ids)

    def hits(self, rows: np.ndarray, scores: np.ndarray) -> list[Hit]:
        return [Hit(str(self.ids[r]), float(s)) for r, s in zip(rows, scores) if r >= 0]


@dataclass
class StageTimer:
    stages: list[StageStats] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str, n_in: int) -> Iterator[dict]:
        out = {"n_out": 0}
        t0 = time.perf_counter()
        yield out
        self.stages.append(StageStats(name, n_in, int(out["n_out"]), (time.perf_counter() - t0) * 1000))


def as_query(query: str | Query) -> Query:
    return query if isinstance(query, Query) else Query(query)
