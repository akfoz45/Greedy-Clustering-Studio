import numpy as np

from clustering_studio.core import kruskal_cluster
from clustering_studio.experiments import discover, run_all
from clustering_studio.gui.plots import ClusterFigure, cluster_colors, k_effect_figure


def _blobs(seed=0, n=40):
    rng = np.random.default_rng(seed)
    return np.vstack([c + rng.normal(0, 0.3, (n, 2)) for c in ([0, 0], [6, 6], [0, 7])])


def test_cluster_colors_shapes():
    for k in (1, 5, 10, 15, 25):
        assert cluster_colors(k).shape == (k, 4)


def test_cluster_figure_and_edge_toggle(tmp_path):
    pts = _blobs()
    res = kruskal_cluster(pts, 3)
    cf = ClusterFigure()
    cf.show_original(pts, "x", "y")
    cf.show_result(pts, res)
    assert cf._edges is not None and cf._edges.get_visible()
    cf.set_edges_visible(False)
    assert not cf._edges.get_visible()
    cf.show_result(pts, res)  # yeniden çizimde durum korunur
    assert not cf._edges.get_visible()
    cf.figure.savefig(tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0


def test_k_equals_n_has_no_edges_and_still_draws(tmp_path):
    pts = _blobs(n=3)
    cf = ClusterFigure()
    cf.show_result(pts, kruskal_cluster(pts, len(pts)))
    assert cf._edges is None


def test_k_effect_figure(tmp_path):
    pts = _blobs()
    fig = k_effect_figure(pts, [kruskal_cluster(pts, k) for k in (2, 3, 5)], "t")
    fig.savefig(tmp_path / "k.png")
    assert (tmp_path / "k.png").exists()


def test_experiments_end_to_end(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(1)
    for name, n in (("flame.txt", 120), ("Spiral.txt", 150), ("aggregation.txt", 200)):
        pts = np.vstack([c + rng.normal(0, 0.4, (n // 2, 2)) for c in ([0, 0], [5, 5])])
        (data / name).write_text(
            "\n".join(f"{x:.4f}\t{y:.4f}\t1" for x, y in pts), encoding="utf-8")
    (data / "mall_customers.csv").write_text(
        "CustomerID,Genre,Annual Income (k$),Spending Score (1-100)\n"
        + "\n".join(f"{i},Male,{rng.integers(10, 100)},{rng.integers(1, 100)}" for i in range(60)),
        encoding="utf-8")
    assert [s.name for s, _ in discover(data)] == [
        "Aggregation", "Spiral", "Flame", "Mall Customers"]

    out = tmp_path / "out"
    info = run_all(data, out, repeats=1, sizes=(50, 100, 200))
    assert info["found"] == 4
    assert (out / "summary.csv").exists() and (out / "summary.md").exists()
    assert (out / "k_effect.csv").exists() and (out / "scaling.csv").exists()
    assert (out / "scaling.png").exists()
    assert len(list((out / "figures").glob("*.png"))) == 4
    assert len(list(out.glob("k_effect_*.png"))) == 3
