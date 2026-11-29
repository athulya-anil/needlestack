import numpy as np
import pytest

from needlestack.embed.xla import bucket_for, encode_planned, plan_batches

BUCKETS = (64, 128, 256, 512)


@pytest.mark.parametrize("n_tokens,want", [(1, 64), (64, 64), (65, 128), (300, 512), (512, 512)])
def test_bucket_for_picks_smallest_bucket_that_fits(n_tokens, want):
    assert bucket_for(n_tokens, BUCKETS) == want


def test_bucket_for_clamps_overlong_input_to_largest_bucket():
    assert bucket_for(9999, BUCKETS) == 512


def test_plan_covers_every_row_once_within_batch_and_bucket_limits():
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 600, size=1000).tolist()

    plan = plan_batches(lengths, batch_size=32, buckets=BUCKETS)

    seen = [i for _, idx in plan for i in idx]
    assert sorted(seen) == list(range(1000))
    assert all(len(idx) <= 32 for _, idx in plan)
    assert all(min(lengths[i], 512) <= bucket for bucket, idx in plan for i in idx)


def test_plan_uses_one_shape_per_bucket():
    lengths = [10] * 70 + [100] * 5

    plan = plan_batches(lengths, batch_size=32, buckets=BUCKETS)

    assert [(b, len(idx)) for b, idx in plan] == [(64, 32), (64, 32), (64, 6), (128, 5)]


def test_encode_planned_restores_input_order():
    lengths = [500, 3, 70, 3, 200]

    def run_batch(indices, bucket):
        return np.array([[i, bucket] for i in indices], dtype=np.float32)

    out = encode_planned(lengths, batch_size=2, buckets=BUCKETS, run_batch=run_batch)

    assert out[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert out[:, 1].tolist() == [512, 64, 128, 64, 256]


def test_encode_planned_rejects_wrong_row_count():
    def run_batch(indices, bucket):
        return np.zeros((len(indices) + 1, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="rows"):
        encode_planned([5, 5], batch_size=2, buckets=BUCKETS, run_batch=run_batch)


def test_encode_planned_handles_empty_input():
    out = encode_planned([], batch_size=2, buckets=BUCKETS, run_batch=lambda i, b: None, dim=4)
    assert out.shape == (0, 4)
