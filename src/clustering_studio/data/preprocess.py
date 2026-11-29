"""Özellik seçimi, alt örnekleme ve ölçekleme."""

from __future__ import annotations

import numpy as np
import pandas as pd

SCALINGS = ("none", "minmax", "zscore")


def select_xy(df: pd.DataFrame, xcol: str, ycol: str) -> tuple[np.ndarray, np.ndarray]:
    """İki sayısal sütunu seçer; NaN içeren satırları atar.

    Dönüş: (points (n,2), idx) ; idx = noktaların df içindeki satır konumları.
    Etiket gibi diğer sütunlar algoritmaya hiç girmez.
    """
    if xcol == ycol:
        raise ValueError("X ve Y özellikleri farklı olmalıdır.")

    sub = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(mask)

    return sub.to_numpy(dtype=float)[idx], idx


def subsample_indices(n: int, max_n: int, seed: int = 42) -> np.ndarray:
    """n > max_n ise sabit tohumlu, sıralı, tekrarsız rastgele alt küme indeksleri."""
    if n <= max_n:
        return np.arange(n)

    rng = np.random.default_rng(seed)

    return np.sort(rng.choice(n, size=max_n, replace=False))


def scale_points(points: np.ndarray, method: str = "none") -> np.ndarray:
    """'none' | 'minmax' ([0,1]) | 'zscore' (ortalama 0, std 1)."""
    pts = np.asarray(points, dtype=float)

    if method == "none":
        return pts.copy()

    if method == "minmax":
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.where(hi - lo == 0, 1.0, hi - lo)
        return (pts - lo) / span

    if method == "zscore":
        std = pts.std(axis=0)
        std = np.where(std == 0, 1.0, std)
        return (pts - pts.mean(axis=0)) / std
        
    raise ValueError(f"Bilinmeyen ölçekleme: {method!r}. Seçenekler: {SCALINGS}")
