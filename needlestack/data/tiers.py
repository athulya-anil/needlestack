"""Nested corpus tiers.

One master ordering is built once: every relevant doc for the eval queries, then the
labeled corpora's other docs (in-domain hard negatives), then distractors. The first two
parts are shuffled with a fixed seed; distractors keep the (already seeded-random) order
they arrive in, so a bigger distractor sample extends the same ordering.

A tier of size N is the first N rows, so 10K is a subset of 100K is a subset of 1M,
and every tier holds every relevant doc."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from needlestack.data.beir import CORPUS_COLUMNS, BeirSet


@dataclass(frozen=True)
class EvalSet:
    queries: pd.DataFrame  # query_id, domain, text
    qrels: pd.DataFrame  # query_id, doc_id, score

    def qrels_dict(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for qid, did, score in self.qrels[["query_id", "doc_id", "score"]].itertuples(index=False):
            out.setdefault(qid, {})[did] = int(score)
        return out

    def relevant_doc_ids(self) -> set[str]:
        return set(self.qrels.loc[self.qrels["score"] > 0, "doc_id"])


def select_eval_queries(sets: Sequence[BeirSet], max_queries: Mapping[str, int | None], seed: int) -> EvalSet:
    queries, qrels = [], []
    for s in sets:
        cap = max_queries.get(s.name)
        q = s.queries.sample(frac=1.0, random_state=seed)
        if cap is not None:
            q = q.head(cap)
        q = q.sort_values("query_id").reset_index(drop=True)
        queries.append(q)
        qrels.append(s.qrels[s.qrels["query_id"].isin(set(q["query_id"]))])
    return EvalSet(pd.concat(queries, ignore_index=True), pd.concat(qrels, ignore_index=True))


def _shuffled(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    order = np.random.default_rng(seed).permutation(len(df))
    return df.iloc[order].reset_index(drop=True)


def build_master_order(
    sets: Sequence[BeirSet],
    eval_set: EvalSet,
    distractors: pd.DataFrame,
    seed: int,
    max_relevant_docs: int | None = None,
) -> pd.DataFrame:
    labeled = pd.concat([s.corpus for s in sets], ignore_index=True)
    rel_ids = eval_set.relevant_doc_ids()
    missing = rel_ids - set(labeled["doc_id"])
    if missing:
        raise ValueError(f"{len(missing)} relevant docs are not in any labeled corpus, e.g. {next(iter(missing))}")
    if max_relevant_docs is not None and len(rel_ids) > max_relevant_docs:
        raise ValueError(f"{len(rel_ids)} relevant docs exceeds max_relevant_docs={max_relevant_docs}")

    is_rel = labeled["doc_id"].isin(rel_ids)
    parts = [
        _shuffled(labeled[is_rel], seed).assign(source="relevant"),
        _shuffled(labeled[~is_rel], seed + 1).assign(source="in_domain"),
        distractors[CORPUS_COLUMNS].reset_index(drop=True).assign(source="distractor"),
    ]
    master = pd.concat(parts, ignore_index=True)
    dupes = master["doc_id"].duplicated()
    if dupes.any():
        raise ValueError(f"duplicate doc ids across sources, e.g. {master.loc[dupes, 'doc_id'].iloc[0]}")
    return master


def tier(master: pd.DataFrame, n: int) -> pd.DataFrame:
    if n > len(master):
        raise ValueError(f"tier {n:,} needs more docs than the {len(master):,} available")
    n_rel = int((master["source"] == "relevant").sum())
    if n < n_rel:
        raise ValueError(f"tier {n:,} is smaller than the {n_rel:,} relevant docs")
    return master.iloc[:n]


def composition(master: pd.DataFrame, n: int) -> dict:
    t = tier(master, n)
    return {
        "n_docs": n,
        "by_source": t["source"].value_counts().to_dict(),
        "by_domain": t["domain"].value_counts().to_dict(),
    }
