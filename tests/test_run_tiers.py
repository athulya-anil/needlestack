"""The tier experiment runner on a tiny synthetic corpus: every pipeline produces a result
file, finished results are skipped on re-run, indexes are freed after their last use, and
the alignment checks catch embeddings that don't belong to the docs."""

import json

import numpy as np
import pytest
from fakes import DIM, HashEncoder, OverlapReranker

from needlestack.config import load_config
from needlestack.embed.sharded import fingerprint
from needlestack.eval.harness import EvalQuery
from needlestack.experiments.checks import check_alignment, spot_check
from needlestack.experiments.run_tiers import PIPELINES, TierContext, last_use, run_tier
from needlestack.experiments.summary import summarize
from needlestack.pipelines.base import DocStore

TOPICS = {
    "finance": ["roth ira contribution", "index fund expense ratio", "emergency savings account"],
    "science": ["protein folding structure", "vaccine immune response", "gene expression cells"],
    "misc": ["cat food brands", "football world cup", "pasta recipe tomato"],
}


def _cfg():
    cfg = load_config()
    up = lambda section, **kw: getattr(cfg, section).model_copy(update=kw)  # noqa: E731
    return cfg.model_copy(update={
        "hnsw": up("hnsw", m=8, ef_construction=40, ef_search=64),
        "ivf": up("ivf", nlist=4, nprobe=4, pq_m=8, pq_nbits=4, train_size=1000),
        "partitions": up("partitions", n_partitions=3, n_probe=2, min_ann_size=50, kmeans_train_size=1000),
        "pipeline": up("pipeline", candidate_k=20),
        "runtime": up("runtime", warmup_queries=2),
    })


@pytest.fixture(scope="module")
def ctx():
    texts, domains, qrels, queries = [], [], {}, []
    for domain, phrases in TOPICS.items():
        for i in range(60):
            texts.append(f"{phrases[i % 3]} note {domain} {i}")
            domains.append(domain)
    ids = np.array([f"d{i}" for i in range(len(texts))])
    enc = HashEncoder()
    for domain, phrases in TOPICS.items():
        for j, phrase in enumerate(phrases):
            qid = f"q_{domain}_{j}"
            qrels[qid] = {str(ids[r]): 1 for r, t in enumerate(texts) if t.startswith(phrase)}
            queries.append(EvalQuery(qid, phrase, domain, enc.encode_queries([phrase])[0]))
    docs = DocStore(ids, texts, np.array(domains))
    return TierContext(
        cfg=_cfg(), n=len(texts), docs=docs, vectors=enc.encode_docs(texts),
        queries=tuple(queries), qrels=qrels, encoder=enc, reranker=OverlapReranker(),
    )


def test_every_pipeline_writes_a_result(ctx, tmp_path):
    run_tier(ctx, tmp_path, PIPELINES)
    for name in PIPELINES:
        out = json.loads((tmp_path / f"{name}.json").read_text())
        assert out["pipeline"] == name
        assert out["n_docs"] == ctx.n
        assert out["metrics"]["n_queries"] == len(ctx.queries)
        assert 0 < out["metrics"]["ndcg@10"] <= 1
        assert "run" not in out  # 100 ids x 998 queries per file is too big to keep
    indexes = json.loads((tmp_path / "indexes.json").read_text())
    assert {"bm25", "exact", "hnsw", "ivf_flat", "ivfpq", "partitions"} <= indexes.keys()
    assert all(v["build_seconds"] >= 0 and v["memory_bytes"] > 0 for v in indexes.values())


def test_obvious_queries_score_well(ctx, tmp_path):
    run_tier(ctx, tmp_path, ["bm25", "full"])
    for name in ("bm25", "full"):
        out = json.loads((tmp_path / f"{name}.json").read_text())
        assert out["metrics"]["ndcg@10"] > 0.9


def test_rerank_latency_is_measured_without_the_cache(ctx, tmp_path):
    run_tier(ctx, tmp_path, ["hybrid", "hybrid_rerank"])
    out = json.loads((tmp_path / "hybrid_rerank.json").read_text())
    assert out["first_stage"] == "hybrid"
    assert out["rerank_latency"]["p50_ms"] >= 0
    assert "rerank" not in out["stages"]  # cached rerank timings would be meaningless
    probe = json.loads((tmp_path / "constant_costs.json").read_text())
    assert probe["rerank"]["n_candidates"] == ctx.cfg.pipeline.candidate_k


def test_finished_results_are_skipped(ctx, tmp_path):
    run_tier(ctx, tmp_path, ["bm25"])
    path = tmp_path / "bm25.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "marker": 1}))
    run_tier(ctx, tmp_path, ["bm25"])
    assert json.loads(path.read_text())["marker"] == 1
    run_tier(ctx, tmp_path, ["bm25"], force=True)
    assert "marker" not in json.loads(path.read_text())


def test_unknown_pipeline_is_rejected(ctx, tmp_path):
    with pytest.raises(ValueError, match="unknown pipeline"):
        run_tier(ctx, tmp_path, ["nope"])


def test_last_use_frees_each_index_after_its_final_pipeline():
    last = last_use(["exact_dense", "ann_hnsw", "hybrid", "bm25"])
    assert last["exact"] == "exact_dense"
    assert last["hnsw"] == "hybrid"
    assert last["bm25"] == "bm25"


def _manifest_dir(tmp_path, ids, shard_size):
    shards = {}
    for i in range(0, len(ids), shard_size):
        part = ids[i : i + shard_size]
        shards[str(i // shard_size)] = {"n": len(part), "sha1": fingerprint(part)}
    (tmp_path / "manifest.json").write_text(json.dumps({"shard_size": shard_size, "dim": DIM, "shards": shards}))
    return tmp_path


def test_check_alignment_accepts_a_prefix_of_the_embedded_docs(tmp_path):
    ids = [f"d{i}" for i in range(25)]
    emb_dir = _manifest_dir(tmp_path, ids, shard_size=10)
    check_alignment(emb_dir, ids)
    check_alignment(emb_dir, ids[:20])  # whole shards
    check_alignment(emb_dir, ids[:15])  # ends mid-shard


def test_check_alignment_rejects_other_docs(tmp_path):
    ids = [f"d{i}" for i in range(25)]
    emb_dir = _manifest_dir(tmp_path, ids, shard_size=10)
    with pytest.raises(ValueError, match="shard 1"):
        check_alignment(emb_dir, ids[:10] + ["x"] + ids[11:])
    with pytest.raises(ValueError, match="only"):
        check_alignment(emb_dir, ids + ["d25"])


def test_spot_check_catches_shuffled_vectors(ctx):
    spot_check(ctx.encoder, ctx.docs, ctx.vectors, n=16, seed=0)
    shuffled = ctx.vectors[::-1].copy()
    with pytest.raises(ValueError, match="cosine"):
        spot_check(ctx.encoder, ctx.docs, shuffled, n=16, seed=0)


def test_summary_table(ctx, tmp_path):
    run_tier(ctx, tmp_path / f"n{ctx.n}", ["bm25", "hybrid", "hybrid_rerank"])
    rows = summarize(tmp_path)
    by = {r["pipeline"]: r for r in rows}
    assert set(by) == {"bm25", "hybrid", "hybrid_rerank"}
    assert by["bm25"]["n_docs"] == ctx.n
    rr = by["hybrid_rerank"]
    assert rr["p50_ms"] == pytest.approx(by["hybrid"]["p50_ms"] + rr["rerank_p50_ms"])


def test_meta_is_recorded_in_every_result(ctx, tmp_path):
    from dataclasses import replace

    run_tier(replace(ctx, meta={"hardware": {"gpu": "fake"}}), tmp_path, ["bm25", "dense_rerank"])
    for name in ("bm25", "dense_rerank"):
        assert json.loads((tmp_path / f"{name}.json").read_text())["hardware"] == {"gpu": "fake"}


def test_plots_are_written_for_every_figure(ctx, tmp_path):
    from needlestack.experiments.plots import make_plots

    tiers = tmp_path / "tiers"
    run_tier(ctx, tiers / f"n{ctx.n}", ["bm25", "ann_hnsw", "dense_rerank"])
    made = make_plots(tiers, tmp_path / "plots")
    assert {p.name for p in made} == {
        "ndcg_vs_corpus.png", "latency_vs_corpus.png", "quality_vs_latency.png", "index_size_vs_corpus.png",
    }
    assert all(p.stat().st_size > 0 for p in made)


def test_paired_bootstrap_detects_a_real_difference_and_not_noise():
    from needlestack.experiments.significance import paired_bootstrap

    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, 500)
    better = paired_bootstrap(a, a + 0.05)
    assert better["ci_low"] > 0 and better["p_value"] < 0.01
    same = paired_bootstrap(a, a + rng.normal(0, 0.01, 500) - 0.0)
    assert same["ci_low"] < 0 < same["ci_high"]
    with pytest.raises(ValueError):
        paired_bootstrap(a, a[:10])


def test_comparisons_read_per_query_scores(ctx, tmp_path):
    from needlestack.experiments.significance import compare_all

    run_tier(ctx, tmp_path / f"n{ctx.n}", ["exact_dense", "ann_hnsw"])
    rows = compare_all(tmp_path)
    assert [(r["baseline"], r["challenger"]) for r in rows] == [("exact_dense", "ann_hnsw")]
    assert rows[0]["n_queries"] == len(ctx.queries)
