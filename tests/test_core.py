import itertools

import numpy as np
import pytest

from clustering_studio.core import DisjointSet, get_metric, kruskal_cluster


def test_dsu_basic():
    d = DisjointSet(5)
    assert d.components == 5
    assert d.union(0, 1) and d.union(1, 2)
    assert not d.union(0, 2)
    assert d.find(0) == d.find(2) != d.find(3)
    assert d.components == 3


@pytest.mark.parametrize("name,expected", [("euclidean", 5.0), ("manhattan", 7.0), ("chebyshev", 4.0)])
def test_metrics(name, expected):
    pts = np.array([[0.0, 0.0], [3.0, 4.0]])
    out = get_metric(name)(pts, np.array([0]), np.array([1]))
    assert out[0] == pytest.approx(expected)


def test_unknown_metric():
    with pytest.raises(ValueError):
        get_metric("cosine")


def test_three_obvious_clusters():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 10], [-10, 10]], dtype=float)
    pts = np.vstack([c + rng.normal(0, 0.3, (20, 2)) for c in centers])
    r = kruskal_cluster(pts, 3)
    assert sorted(r.cluster_sizes.tolist()) == [20, 20, 20]

    for g in range(3):
        assert len(set(r.labels[g * 20:(g + 1) * 20])) == 1


@pytest.mark.parametrize("k", [1, 2, 5, 30])
def test_edge_count_and_labels(k):
    pts = np.random.default_rng(1).random((30, 2))
    r = kruskal_cluster(pts, k)
    assert len(r.edges) == 30 - k
    assert set(r.labels.tolist()) == set(range(k))
    assert r.cluster_sizes.sum() == 30
    assert (r.cluster_sizes > 0).all()
    assert r.elapsed >= 0


def test_k_equals_n_each_point_own_cluster():
    pts = np.random.default_rng(2).random((8, 2))
    r = kruskal_cluster(pts, 8)
    assert len(set(r.labels.tolist())) == 8 and len(r.edges) == 0


@pytest.mark.parametrize("k", [0, 11, -1])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        kruskal_cluster(np.random.default_rng(3).random((10, 2)), k)


def test_duplicate_points():
    pts = np.array([[1.0, 1.0]] * 5 + [[9.0, 9.0]] * 5)
    r = kruskal_cluster(pts, 2)
    assert sorted(r.cluster_sizes.tolist()) == [5, 5]


def _naive_single_linkage(pts, k, metric):
    """Bağımsız O(n^3) referans: en yakın iki kümeyi tekrar tekrar birleştir."""
    f = get_metric(metric)
    clusters = [{i} for i in range(len(pts))]

    def dist(a, b):
        ii, jj = zip(*itertools.product(a, b))
        return f(pts, np.array(ii), np.array(jj)).min()

    while len(clusters) > k:
        best = min(
            ((dist(clusters[a], clusters[b]), a, b)
             for a in range(len(clusters)) for b in range(a + 1, len(clusters))),
        )
        _, a, b = best
        clusters[a] |= clusters[b]
        del clusters[b]
        
    return {frozenset(c) for c in clusters}


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
@pytest.mark.parametrize("k", [2, 4])
def test_matches_naive_single_linkage(metric, k):
    pts = np.random.default_rng(42).random((25, 2))
    r = kruskal_cluster(pts, k, metric)
    ours = {frozenset(np.flatnonzero(r.labels == g).tolist()) for g in range(k)}
    assert ours == _naive_single_linkage(pts, k, metric)
