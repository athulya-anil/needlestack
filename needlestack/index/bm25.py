from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import bm25s
import numpy as np

META = "needlestack_bm25.json"


def _stemmer(name: str | None) -> Any:
    if not name:
        return None
    import Stemmer

    return Stemmer.Stemmer(name)


@dataclass(frozen=True)
class BM25Index:
    retriever: Any
    n_docs: int
    stemmer_name: str | None
    stopwords: str
    n_threads: int = 0

    name = "bm25"

    @classmethod
    def build(
        cls,
        texts: Sequence[str],
        k1: float,
        b: float,
        method: str,
        stemmer: str | None,
        stopwords: str = "en",
        n_threads: int = 0,
    ) -> "BM25Index":
        tokens = bm25s.tokenize(list(texts), stopwords=stopwords, stemmer=_stemmer(stemmer), show_progress=False)
        retriever = bm25s.BM25(k1=k1, b=b, method=method)
        retriever.index(tokens, show_progress=False)
        return cls(retriever, len(texts), stemmer, stopwords, n_threads)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(path), show_progress=False)
        meta = {"n_docs": self.n_docs, "stemmer": self.stemmer_name, "stopwords": self.stopwords}
        (path / META).write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path, n_threads: int = 0, mmap: bool = False) -> "BM25Index":
        meta_path = path / META
        if not meta_path.exists():
            raise FileNotFoundError(f"no bm25 index at {path}")
        meta = json.loads(meta_path.read_text())
        retriever = bm25s.BM25.load(str(path), mmap=mmap, show_progress=False)
        return cls(retriever, meta["n_docs"], meta["stemmer"], meta["stopwords"], n_threads)

    def _tokenize(self, queries: Sequence[str]) -> list[list[str]]:
        return bm25s.tokenize(
            list(queries), stopwords=self.stopwords, stemmer=_stemmer(self.stemmer_name),
            return_ids=False, show_progress=False,
        )

    def search(self, queries: Sequence[str], k: int, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Rows with no lexical match (score 0) come back as -1."""
        kk = min(k, self.n_docs)
        mask = None
        if allowed is not None:
            mask = np.zeros(self.n_docs, dtype=np.float32)
            mask[np.asarray(allowed, dtype=np.int64)] = 1.0
        rows, scores = self.retriever.retrieve(
            self._tokenize(queries), k=kk, show_progress=False, n_threads=self.n_threads, weight_mask=mask,
        )
        rows = np.where(scores > 0, rows, -1).astype(np.int64)
        scores = scores.astype(np.float32)
        if kk < k:
            rows = np.pad(rows, ((0, 0), (0, k - kk)), constant_values=-1)
            scores = np.pad(scores, ((0, 0), (0, k - kk)))
        return scores, rows

    def memory_bytes(self) -> int:
        return int(sum(v.nbytes for v in self.retriever.scores.values() if isinstance(v, np.ndarray)))

    def __len__(self) -> int:
        return self.n_docs
