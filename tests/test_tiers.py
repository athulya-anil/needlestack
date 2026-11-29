import pandas as pd
import pytest

from needlestack.data.beir import BeirSet
from needlestack.data.tiers import build_master_order, composition, select_eval_queries, tier

SEED = 7


def _set(name, n_docs, qrels):
    corpus = pd.DataFrame({
        "doc_id": [f"{name}:{i}" for i in range(n_docs)],
        "domain": name,
        "title": "",
        "text": [f"{name} doc {i}" for i in range(n_docs)],
    })
    q = pd.DataFrame(qrels, columns=["query_id", "doc_id", "score"])
    queries = pd.DataFrame({"query_id": sorted(q["query_id"].unique()), "domain": name})
    queries["text"] = queries["query_id"]
    return BeirSet(name, corpus, queries, q)


def _fixture():
    a = _set("a", 20, [("a:q1", "a:0", 1), ("a:q1", "a:1", 0), ("a:q2", "a:5", 2), ("a:q3", "a:9", 1)])
    b = _set("b", 10, [("b:q1", "b:3", 1), ("b:q2", "b:4", 1)])
    distractors = pd.DataFrame({
        "doc_id": [f"m:{i}" for i in range(100)], "domain": "m", "title": "", "text": "x",
    })
    return [a, b], distractors


def _master(max_queries=None, seed=SEED):
    sets, distractors = _fixture()
    ev = select_eval_queries(sets, max_queries or {}, seed)
    return ev, build_master_order(sets, ev, distractors, seed)


def test_relevant_docs_come_first_and_score_zero_is_not_relevant():
    ev, master = _master()
    assert ev.relevant_doc_ids() == {"a:0", "a:5", "a:9", "b:3", "b:4"}
    assert set(master["doc_id"].iloc[:5]) == ev.relevant_doc_ids()
    assert (master["source"].iloc[:5] == "relevant").all()


def test_in_domain_negatives_before_distractors():
    _, master = _master()
    sources = master["source"].tolist()
    assert sources == ["relevant"] * 5 + ["in_domain"] * 25 + ["distractor"] * 100


def test_tiers_are_nested_and_always_hold_relevant_docs():
    ev, master = _master()
    small, mid, big = (set(tier(master, n)["doc_id"]) for n in (8, 40, 130))
    assert small < mid < big
    for t in (small, mid, big):
        assert ev.relevant_doc_ids() <= t


def test_same_seed_same_order_different_seed_different_order():
    _, m1 = _master()
    _, m2 = _master()
    _, m3 = _master(seed=SEED + 100)
    assert m1["doc_id"].tolist() == m2["doc_id"].tolist()
    assert m1["doc_id"].tolist() != m3["doc_id"].tolist()


def test_query_cap_shrinks_relevant_set():
    ev, master = _master(max_queries={"a": 1})
    assert ev.queries["domain"].value_counts()["a"] == 1
    assert len(ev.relevant_doc_ids()) == 3
    # docs relevant only to dropped queries become ordinary in-domain negatives
    assert (master["source"] == "in_domain").sum() == 27


def test_tier_too_big_or_too_small_raises():
    _, master = _master()
    with pytest.raises(ValueError, match="needs more docs"):
        tier(master, 131)
    with pytest.raises(ValueError, match="smaller than"):
        tier(master, 4)


def test_relevant_budget_enforced():
    sets, distractors = _fixture()
    ev = select_eval_queries(sets, {}, SEED)
    with pytest.raises(ValueError, match="max_relevant_docs"):
        build_master_order(sets, ev, distractors, SEED, max_relevant_docs=4)


def test_duplicate_ids_rejected():
    sets, distractors = _fixture()
    ev = select_eval_queries(sets, {}, SEED)
    clash = pd.concat([distractors, sets[0].corpus.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        build_master_order(sets, ev, clash, SEED)


def test_composition_counts():
    _, master = _master()
    comp = composition(master, 10)
    assert comp["by_source"] == {"relevant": 5, "in_domain": 5}
    assert sum(comp["by_domain"].values()) == 10


def test_bigger_distractor_sample_extends_same_order():
    sets, distractors = _fixture()
    ev = select_eval_queries(sets, {}, SEED)
    small = build_master_order(sets, ev, distractors.head(40), SEED)
    big = build_master_order(sets, ev, distractors, SEED)
    assert big["doc_id"].tolist()[: len(small)] == small["doc_id"].tolist()


def test_distractor_sample_order_is_prefix_stable():
    from needlestack.data.distractors import sample_order

    assert sample_order(1000, 50, 3).tolist() == sample_order(1000, 500, 3)[:50].tolist()
    with pytest.raises(ValueError):
        sample_order(10, 11, 3)


def test_read_rows_keeps_requested_order(tmp_path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from needlestack.data.distractors import read_rows

    table = pa.table({"_id": [str(i) for i in range(100)], "title": [""] * 100, "text": [f"t{i}" for i in range(100)]})
    path = tmp_path / "c.parquet"
    pq.write_table(table, path, row_group_size=7)
    rows = np.array([93, 2, 50, 7])
    assert read_rows(path, rows)["_id"].tolist() == ["93", "2", "50", "7"]
