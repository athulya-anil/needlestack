"""Distractor pool: MS MARCO passages, used only to grow the haystack.

The sample is a prefix of one seeded permutation of all 8.8M passages, so asking for
5M later keeps the same first 1M (tiers stay nested). Rows are read one row group at a
time to keep memory flat."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from needlestack.data.beir import CORPUS_COLUMNS

log = logging.getLogger(__name__)

MSMARCO_REPO = "BeIR/msmarco"
MSMARCO_FILE = "corpus/corpus-00000-of-00001.parquet"


def msmarco_path(data_dir: Path) -> Path:
    path = data_dir / "raw" / "msmarco" / MSMARCO_FILE
    if not path.exists():
        from huggingface_hub import hf_hub_download

        log.info("downloading %s (1.6 GB)", MSMARCO_FILE)
        hf_hub_download(MSMARCO_REPO, MSMARCO_FILE, repo_type="dataset", local_dir=str(data_dir / "raw" / "msmarco"))
    return path


def sample_order(n_total: int, n: int, seed: int) -> np.ndarray:
    if n > n_total:
        raise ValueError(f"asked for {n:,} distractors, pool has {n_total:,}")
    return np.random.default_rng(seed).permutation(n_total)[:n]


def read_rows(path: Path, rows: np.ndarray) -> pd.DataFrame:
    """Read the given absolute row numbers, returned in the order given."""
    f = pq.ParquetFile(path)
    want = pd.Series(np.arange(len(rows)), index=rows)
    parts, offset = [], 0
    for g in range(f.num_row_groups):
        size = f.metadata.row_group(g).num_rows
        in_group = want[(want.index >= offset) & (want.index < offset + size)]
        if len(in_group):
            table = f.read_row_group(g, columns=["_id", "title", "text"]).take(in_group.index.to_numpy() - offset)
            parts.append(table.to_pandas().assign(_pos=in_group.to_numpy()))
        offset += size
    df = pd.concat(parts, ignore_index=True).sort_values("_pos")
    return df.drop(columns="_pos").reset_index(drop=True)


def load_msmarco_distractors(data_dir: Path, n: int, seed: int) -> pd.DataFrame:
    cache = data_dir / "distractors" / f"msmarco_n{n}_seed{seed}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    path = msmarco_path(data_dir)
    rows = sample_order(pq.ParquetFile(path).metadata.num_rows, n, seed)
    raw = read_rows(path, rows)
    df = pd.DataFrame({
        "doc_id": "msmarco:" + raw["_id"].astype(str),
        "domain": "msmarco",
        "title": raw["title"].fillna("").astype(str),
        "text": raw["text"].fillna("").astype(str),
    })[CORPUS_COLUMNS]
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df
