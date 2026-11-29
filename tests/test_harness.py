import pytest

from needlestack.eval.harness import EvalQuery, latency_summary, run_pipeline
from needlestack.pipelines.base import Hit, SearchResult, StageStats, as_query


class Canned:
    name = "canned"

    def __init__(self, answers):
        self.answers = answers
        self.calls = 0

    def search(self, query, k):
        self.calls += 1
        ids = self.answers[as_query(query).text][:k]
        return SearchResult(
            tuple(Hit(d, 1.0) for d in ids),
            (StageStats("a", 100, 10, 2.0), StageStats("b", 10, len(ids), 3.0)),
        )


def test_run_pipeline_metrics_latency_and_warmup():
    queries = [EvalQuery("q1", "x", "fin"), EvalQuery("q2", "y", "sci")]
    qrels = {"q1": {"d1": 1}, "q2": {"d9": 1}}
    p = Canned({"x": ["d1", "d2"], "y": ["d3", "d9"]})
    out = run_pipeline(p, queries, qrels, k=10, warmup=1)
    assert p.calls == 3
    assert out["metrics"]["n_queries"] == 2
    assert out["metrics"]["mrr@10"] == pytest.approx(0.75)
    assert out["metrics_by_domain"]["fin"]["mrr@10"] == 1.0
    assert out["latency"]["p50_ms"] == pytest.approx(5.0)
    assert out["stages"]["a"]["mean_n_in"] == 100
    assert out["run"]["q2"] == ["d3", "d9"]


def test_latency_summary_percentiles():
    s = latency_summary(list(range(1, 101)))
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert latency_summary([]) == {}
