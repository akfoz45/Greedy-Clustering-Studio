"""Uzaklık metrikleri.

Her metrik, (n, 2) nokta dizisi ile i ve j indeks dizilerini alır ve
points[i] ile points[j] arasındaki uzaklıkları vektörel olarak döndürür.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def euclidean(points: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    d = points[i] - points[j]
    return np.sqrt((d * d).sum(axis=1))


def manhattan(points: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return np.abs(points[i] - points[j]).sum(axis=1)


def chebyshev(points: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return np.abs(points[i] - points[j]).max(axis=1)


METRICS: dict[str, MetricFn] = {
    "euclidean": euclidean,
    "manhattan": manhattan,
    "chebyshev": chebyshev,
}


def get_metric(name: str) -> MetricFn:
    try:
        return METRICS[name.lower()]
    except KeyError:
        raise ValueError(f"Bilinmeyen metrik: {name!r}. Seçenekler: {sorted(METRICS)}") from None
