"""Load BEIR datasets from the Hugging Face hub and cache them as parquet.

Doc and query ids get a "<dataset>:" prefix so several datasets can share one corpus.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

CORPUS_COLUMNS = ["doc_id", "domain", "title", "text"]


@dataclass(frozen=True)
class BeirSet:
    name: str
    corpus: pd.DataFrame  # doc_id, domain, title, text
    queries: pd.DataFrame  # query_id, domain, text  (only queries with qrels)
    qrels: pd.DataFrame  # query_id, doc_id, score

    def qrels_dict(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for qid, did, score in self.qrels[["query_id", "doc_id", "score"]].itertuples(index=False):
            out.setdefault(qid, {})[did] = int(score)
        return out


def _download(name: str, split: str, out_dir: Path) -> None:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("downloading BeIR/%s", name)
    load_dataset(f"BeIR/{name}", "corpus", split="corpus").to_parquet(out_dir / "corpus.parquet")
    load_dataset(f"BeIR/{name}", "queries", split="queries").to_parquet(out_dir / "queries.parquet")
    load_dataset(f"BeIR/{name}-qrels", split=split).to_parquet(out_dir / "qrels.parquet")


def load_beir(name: str, data_dir: Path, split: str = "test") -> BeirSet:
    raw_dir = data_dir / "beir" / name
    if not (raw_dir / "qrels.parquet").exists():
        _download(name, split, raw_dir)

    prefix = f"{name}:"
    corpus = pd.read_parquet(raw_dir / "corpus.parquet")
    corpus = pd.DataFrame({
        "doc_id": prefix + corpus["_id"].astype(str),
        "domain": name,
        "title": corpus["title"].fillna("").astype(str),
        "text": corpus["text"].fillna("").astype(str),
    })
    if corpus["doc_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate doc ids in corpus")

    qrels = pd.read_parquet(raw_dir / "qrels.parquet")
    qrels = pd.DataFrame({
        "query_id": prefix + qrels["query-id"].astype(str),
        "doc_id": prefix + qrels["corpus-id"].astype(str),
        "score": qrels["score"].astype(int),
    })
    qrels = qrels[qrels["doc_id"].isin(set(corpus["doc_id"]))]

    queries = pd.read_parquet(raw_dir / "queries.parquet")
    queries = pd.DataFrame({
        "query_id": prefix + queries["_id"].astype(str),
        "domain": name,
        "text": queries["text"].astype(str),
    })
    judged = set(qrels.loc[qrels["score"] > 0, "query_id"])
    queries = queries[queries["query_id"].isin(judged)].reset_index(drop=True)
    return BeirSet(name, corpus.reset_index(drop=True), queries, qrels.reset_index(drop=True))


def doc_text(title: str, text: str) -> str:
    """What gets embedded and indexed. Titles matter for SciFact/NFCorpus, FiQA has none."""
    title, text = title.strip(), text.strip()
    return f"{title}\n{text}" if title else text
