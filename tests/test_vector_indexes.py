import numpy as np
import pytest

from needlestack.index.ann import build_flat_sq8, build_hnsw, build_ivf_flat, build_ivfpq
from needlestack.index.exact import ExactIndex, top_k

N, D, K = 2000, 32, 10


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, D)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[:50] + 0.05 * rng.standard_normal((50, D)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return x, q


def _recall(rows, truth):
    return np.mean([len(set(r) & set(t)) / len(t) for r, t in zip(rows, truth)])


def test_top_k_sorted_and_padded():
    vals, rows = top_k(np.array([[0.1, 0.9, 0.5]], dtype=np.float32), 5)
    assert rows[0].tolist() == [1, 2, 0, -1, -1]
    assert vals[0, 0] == pytest.approx(0.9)


def test_exact_finds_self(data):
    x, _ = data
    _, rows = ExactIndex(x).search(x[:5], 1)
    assert rows[:, 0].tolist() == [0, 1, 2, 3, 4]


def test_exact_allowed_restricts_results(data):
    x, q = data
    allowed = np.arange(100, 200)
    _, rows = ExactIndex(x).search(q, K, allowed=allowed)
    assert np.isin(rows, allowed).all()


@pytest.mark.parametrize(
    "build,min_recall",
    [
        (lambda x: build_hnsw(x, m=16, ef_construction=100, ef_search=64), 0.9),
        (lambda x: build_hnsw(x, m=16, ef_construction=100, ef_search=64, sq8=True), 0.85),
        (lambda x: build_ivf_flat(x, nlist=16, nprobe=8, train_size=2000, seed=0), 0.8),
        (lambda x: build_ivfpq(x, nlist=16, nprobe=8, pq_m=8, nbits=8, train_size=2000, seed=0), 0.3),
        (lambda x: build_flat_sq8(x), 0.9),
    ],
)
def test_ann_recall_against_exact(data, build, min_recall):
    x, q = data
    _, truth = ExactIndex(x).search(q, K)
    index = build(x)
    _, rows = index.search(q, K)
    assert len(index) == N
    assert index.memory_bytes() > 0
    assert _recall(rows, truth) >= min_recall


def test_hnsw_ef_search_and_filter(data):
    x, q = data
    _, truth = ExactIndex(x).search(q, K)
    index = build_hnsw(x, m=8, ef_construction=40, ef_search=10)
    _, low = index.with_params(ef_search=10).search(q, K)
    _, high = index.with_params(ef_search=200).search(q, K)
    assert _recall(high, truth) >= _recall(low, truth)
    allowed = np.arange(0, N, 2)
    _, rows = index.search(q, K, allowed=allowed)
    valid = rows[rows >= 0]
    assert np.isin(valid, allowed).all()


def test_ivf_nprobe_all_lists_matches_exact(data):
    x, q = data
    _, truth = ExactIndex(x).search(q, K)
    index = build_ivf_flat(x, nlist=16, nprobe=16, train_size=2000, seed=0)
    _, rows = index.search(q, K)
    assert _recall(rows, truth) == pytest.approx(1.0)


def test_pq_m_must_divide_dim(data):
    x, _ = data
    with pytest.raises(ValueError, match="divide"):
        build_ivfpq(x, nlist=4, nprobe=1, pq_m=5, nbits=8, train_size=500, seed=0)


def test_nlist_leaves_enough_training_points_per_centroid():
    from needlestack.config import MIN_POINTS_PER_CENTROID, IVFConfig

    cfg = IVFConfig(train_size=200_000)
    assert cfg.nlist_for(10_000) == 10_000 // MIN_POINTS_PER_CENTROID  # 4*sqrt(10K)=400 would undertrain
    assert cfg.nlist_for(100_000) == round(4 * 100_000**0.5)
    assert cfg.nlist_for(1_000_000) == 4000
    assert IVFConfig(nlist=400).nlist_for(10_000) == 400  # an explicit nlist is kept
