import numpy as np
import pytest

from needlestack.index.partitions import Partitioning, domain_partitions, kmeans_partitions


def _clustered(n_per=50, d=8, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(d, dtype=np.float32)[:3] * 5
    x = np.concatenate([c + rng.standard_normal((n_per, d)).astype(np.float32) * 0.3 for c in centers])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    domains = np.repeat(["a", "b", "c"], n_per)
    return x, domains


def test_domain_partitions_route_to_own_domain():
    x, domains = _clustered()
    part = domain_partitions(domains, x)
    assert part.names == ("a", "b", "c")
    assert part.sizes().tolist() == [50, 50, 50]
    routed = part.route(x, n_probe=1)[:, 0]
    assert (np.array(part.names)[routed] == domains).mean() > 0.95


def test_kmeans_partitions_cover_every_doc():
    x, _ = _clustered()
    part = kmeans_partitions(x, n_partitions=3, train_size=150, niter=20, seed=0)
    assert part.sizes().sum() == 150
    assert sorted(part.sizes().tolist()) == [50, 50, 50]
    assert np.allclose(np.linalg.norm(part.centroids, axis=1), 1, atol=1e-5)


def test_route_n_probe_bounds_and_order():
    x, domains = _clustered()
    part = domain_partitions(domains, x)
    routed = part.route(x[:1], n_probe=3)
    assert sorted(routed[0].tolist()) == [0, 1, 2]
    assert routed[0, 0] == 0
    with pytest.raises(ValueError):
        part.route(x[:1], n_probe=4)


def test_save_load(tmp_path):
    x, domains = _clustered()
    part = domain_partitions(domains, x)
    part.save(tmp_path / "p.npz")
    loaded = Partitioning.load(tmp_path / "p.npz")
    assert loaded.names == part.names and loaded.strategy == "domain"
    assert np.array_equal(loaded.labels, part.labels)
