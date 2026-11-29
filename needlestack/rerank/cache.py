from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence

import numpy as np

from needlestack.rerank.base import Reranker


class CachedReranker:
    """Cross-encoder scores depend only on (model, query, doc), never on corpus size,
    so every tier and sweep can share them. Latency numbers must use the inner reranker."""

    def __init__(self, inner: Reranker, db_path: Path) -> None:
        self.inner = inner
        self.name = inner.name
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS scores ("
            "model TEXT, query TEXT, doc_id TEXT, score REAL, PRIMARY KEY (model, query, doc_id))"
        )
        self.hits = 0
        self.misses = 0

    def _lookup(self, query: str, doc_ids: Sequence[str]) -> dict[str, float]:
        found: dict[str, float] = {}
        chunk = 500
        for i in range(0, len(doc_ids), chunk):
            part = list(doc_ids[i : i + chunk])
            marks = ",".join("?" * len(part))
            rows = self._db.execute(
                f"SELECT doc_id, score FROM scores WHERE model=? AND query=? AND doc_id IN ({marks})",
                [self.name, query, *part],
            )
            found.update(dict(rows.fetchall()))
        return found

    def score(self, query: str, doc_ids: Sequence[str], doc_texts: Sequence[str]) -> np.ndarray:
        cached = self._lookup(query, doc_ids)
        todo = [i for i, d in enumerate(doc_ids) if d not in cached]
        self.hits += len(doc_ids) - len(todo)
        self.misses += len(todo)
        if todo:
            fresh = self.inner.score(query, [doc_ids[i] for i in todo], [doc_texts[i] for i in todo])
            rows = [(self.name, query, doc_ids[i], float(s)) for i, s in zip(todo, fresh)]
            with self._db:
                self._db.executemany("INSERT OR REPLACE INTO scores VALUES (?,?,?,?)", rows)
            cached = {**cached, **{doc_ids[i]: float(s) for i, s in zip(todo, fresh)}}
        return np.array([cached[d] for d in doc_ids], dtype=np.float32)

    def close(self) -> None:
        self._db.close()
