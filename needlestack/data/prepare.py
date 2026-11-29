"""Build (once) and load the master doc ordering plus the eval queries and qrels."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from needlestack.config import Config
from needlestack.data.beir import doc_text, load_beir
from needlestack.data.distractors import load_msmarco_distractors
from needlestack.data.tiers import EvalSet, build_master_order, composition, select_eval_queries, tier
from needlestack.embed.sharded import fingerprint
from needlestack.pipelines.base import DocStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prepared:
    master: pd.DataFrame
    eval_set: EvalSet

    def docs(self, n: int) -> DocStore:
        t = tier(self.master, n)
        texts = [doc_text(a, b) for a, b in zip(t["title"], t["text"])]
        return DocStore(t["doc_id"].to_numpy(), texts, t["domain"].to_numpy())


def _master_dir(cfg: Config) -> Path:
    return cfg.paths.data_dir / "master" / f"seed{cfg.seed}_d{cfg.data.max_distractors}"


def prepare(cfg: Config) -> Prepared:
    out = _master_dir(cfg)
    if (out / "master.parquet").exists():
        return Prepared(
            pd.read_parquet(out / "master.parquet"),
            EvalSet(pd.read_parquet(out / "queries.parquet"), pd.read_parquet(out / "qrels.parquet")),
        )

    sets = [load_beir(name, cfg.paths.data_dir) for name in cfg.data.labeled]
    caps = {name: c.max_queries for name, c in cfg.data.labeled.items()}
    eval_set = select_eval_queries(sets, caps, cfg.seed)
    if cfg.data.distractor_source != "msmarco":
        raise ValueError(f"unsupported distractor source {cfg.data.distractor_source!r}")
    distractors = load_msmarco_distractors(cfg.paths.data_dir, cfg.data.max_distractors, cfg.seed)
    master = build_master_order(sets, eval_set, distractors, cfg.seed, cfg.data.max_relevant_docs)

    out.mkdir(parents=True, exist_ok=True)
    master.to_parquet(out / "master.parquet", index=False)
    eval_set.queries.to_parquet(out / "queries.parquet", index=False)
    eval_set.qrels.to_parquet(out / "qrels.parquet", index=False)
    summary = {
        "n_master": len(master),
        "master_ids_sha1": fingerprint(master["doc_id"].tolist()),
        "n_eval_queries": len(eval_set.queries),
        "eval_queries_by_domain": eval_set.queries["domain"].value_counts().to_dict(),
        "n_relevant_docs": len(eval_set.relevant_doc_ids()),
        "tiers": [composition(master, n) for n in cfg.data.tiers if n <= len(master)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    log.info("master ordering: %s", json.dumps(summary, default=int))
    return Prepared(master, eval_set)


def master_ids(prepared: Prepared) -> np.ndarray:
    return prepared.master["doc_id"].to_numpy()
