import math

import pytest

from needlestack.eval.metrics import evaluate_run, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k


def test_ndcg_binary_hand_computed():
    # DCG = 1/log2(2) + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3)
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], {"a": 1, "c": 1}, k=3) == pytest.approx(expected)
    assert expected == pytest.approx(0.919721, abs=1e-6)


def test_ndcg_graded_uses_linear_gain():
    # DCG = 1 + 2/log2(3) ; IDCG = 2 + 1/log2(3)
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b"], {"b": 2, "a": 1}, k=10) == pytest.approx(expected)
    assert expected == pytest.approx(0.859719, abs=1e-6)


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, k=10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"a": 1}, k=10) == 0.0


def test_ndcg_cutoff_ignores_hits_below_k():
    assert ndcg_at_k(["x", "a"], {"a": 1}, k=1) == 0.0


def test_ndcg_ideal_is_truncated_at_k():
    # 3 relevant docs, k=1: one hit at rank 1 is perfect
    assert ndcg_at_k(["a"], {"a": 1, "b": 1, "c": 1}, k=1) == pytest.approx(1.0)


def test_zero_score_qrels_are_not_relevant():
    rel = {"a": 0, "b": 1}
    assert recall_at_k(["a"], rel, k=1) == 0.0
    assert mrr_at_k(["a", "b"], rel, k=10) == pytest.approx(0.5)
    assert ndcg_at_k(["b"], rel, k=10) == pytest.approx(1.0)


def test_recall_hand_computed():
    ranked = ["a", "x", "b", "y"]
    rel = {"a": 1, "b": 1, "c": 1}
    assert recall_at_k(ranked, rel, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, rel, k=4) == pytest.approx(2 / 3)


def test_mrr_hand_computed():
    assert mrr_at_k(["x", "y", "a"], {"a": 1}, k=10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "a"], {"a": 1}, k=2) == 0.0
    assert mrr_at_k(["b", "a"], {"a": 1, "b": 1}, k=10) == 1.0


def test_precision_divides_by_k_not_list_length():
    assert precision_at_k(["a", "x"], {"a": 1}, k=10) == pytest.approx(0.1)
    assert precision_at_k(["a", "b", "x"], {"a": 1, "b": 2}, k=2) == 1.0


def test_metrics_reject_queries_without_relevant_docs():
    for fn in (ndcg_at_k, recall_at_k, mrr_at_k, precision_at_k):
        with pytest.raises(ValueError):
            fn(["a"], {"a": 0}, k=10)


def test_metrics_reject_bad_k():
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1}, k=0)


def test_evaluate_run_averages_over_queries():
    run = {"q1": ["a", "x"], "q2": ["x", "b"]}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    out = evaluate_run(run, qrels)
    assert out["n_queries"] == 2
    assert out["mrr@10"] == pytest.approx((1 + 0.5) / 2)
    assert out["recall@100"] == pytest.approx(1.0)
    assert out["ndcg@10"] == pytest.approx((1 + 1 / math.log2(3)) / 2)


def test_evaluate_run_counts_missing_queries_as_zero():
    out = evaluate_run({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}})
    assert out["n_queries"] == 2
    assert out["ndcg@10"] == pytest.approx(0.5)
