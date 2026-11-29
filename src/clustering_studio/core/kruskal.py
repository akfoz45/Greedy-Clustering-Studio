"""Kruskal tabanlı greedy kümeleme (single-linkage).

Fikir
-----
Kruskal, kenarları ağırlığa göre artan sırada gezer ve döngü oluşturmayan
kenarı seçer. MST için n-1 kenar gerekir. Kümeleme için n-k kenar seçilince
durulur; geriye tam olarak k bağlı bileşen (küme) kalır.

Greedy karar: "Şu an birleştirilebilecek, farklı kümelerdeki en yakın
nokta çiftini birleştir."

Karmaşıklık (m = n(n-1)/2 kenar)
    Zaman : O(m log m) = O(n^2 log n)   (kenar sıralama baskın)
    Bellek: O(m) = O(n^2)               (kenar listesi)
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .dsu import DisjointSet
from .metrics import get_metric


@dataclass(frozen=True)
class KruskalResult:
    labels: np.ndarray          # (n,) 0..k-1 küme etiketleri
    edges: np.ndarray           # (n-k, 2) seçilen kenarlar (nokta indeksleri)
    weights: np.ndarray         # (n-k,) seçilen kenar ağırlıkları
    cluster_sizes: np.ndarray   # (k,) küme başına nokta sayısı
    k: int
    n: int
    metric: str
    elapsed: float              # saniye; yalnızca algoritma (yükleme/çizim hariç)


def build_edges(points: np.ndarray, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tam grafın (i<j) kenarlarını ve ağırlıklarını üretir."""
    n = len(points)
    i, j = np.triu_indices(n, k=1)
    w = get_metric(metric)(points, i, j)

    return i, j, w


def kruskal_cluster(points: np.ndarray, k: int, metric: str = "euclidean") -> KruskalResult:
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points (n, 2) biçiminde olmalıdır.")

    n = len(points)

    if not 1 <= k <= n:
        raise ValueError(f"k, 1 ile n={n} arasında olmalıdır (verilen: {k}).")

    t0 = perf_counter()

    need = n - k
    if need == 0:
        labels = np.arange(n, dtype=np.int64)
        sel = np.empty((0, 2), dtype=np.int64)
        sel_w = np.empty(0, dtype=float)
        sizes = np.ones(n, dtype=np.int64)
        return KruskalResult(labels, sel, sel_w, sizes, k, n, metric.lower(), perf_counter() - t0)

    # 1) Tam graf kenarları ve ağırlıkları
    i, j, w = build_edges(points, metric)

    # 2) Ağırlığa göre artan sıralama (stable: eşitlikte deterministik)
    order = np.argsort(w, kind="stable")
    i, j, w = i[order], j[order], w[order]

    # 3) Greedy birleştirme: n-k kenar seçilince dur
    dsu = DisjointSet(n)
    need = n - k
    sel = np.empty((need, 2), dtype=np.int64)
    sel_w = np.empty(need, dtype=float)
    taken = 0
    
    for a, b, wt in zip(i.tolist(), j.tolist(), w.tolist()):
        if taken == need:
            break
        if dsu.union(a, b):
            sel[taken] = (a, b)
            sel_w[taken] = wt
            taken += 1

    # 4) Küme etiketleri (ilk görülme sırasıyla 0..k-1)
    roots = np.fromiter((dsu.find(x) for x in range(n)), dtype=np.int64, count=n)
    _, first_idx, inverse = np.unique(roots, return_index=True, return_inverse=True)
    rank_of_group = np.argsort(np.argsort(first_idx))
    labels = rank_of_group[inverse]
    sizes = np.bincount(labels, minlength=k)

    elapsed = perf_counter() - t0
    return KruskalResult(labels, sel, sel_w, sizes, k, n, metric.lower(), elapsed)
