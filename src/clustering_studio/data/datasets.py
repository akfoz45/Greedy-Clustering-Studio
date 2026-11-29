"""Ödevdeki 18 veri kümesinin kaydı ve sütun önerisi."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .loader import numeric_columns


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    group: str                      # "A" (2B benchmark) veya "B" (gerçek dünya)
    n: int                          # ödevde belirtilen nokta sayısı
    aliases: tuple[str, ...]        # dosya adında aranacak anahtar kelimeler
    x_names: tuple[str, ...] = ()   # B grubu: X özelliği için olası sütun adları
    y_names: tuple[str, ...] = ()
    fallback_idx: tuple[int, int] | None = None  # başlıksız dosyada (x, y) sütun konumu
    ref_k: int | None = None        # yalnızca raporlama için bilinen sınıf sayısı


def _a(name: str, n: int, ref_k: int | None = None) -> DatasetSpec:
    return DatasetSpec(name, "A", n, (name.lower(),), ref_k=ref_k)


ALL_SPECS: tuple[DatasetSpec, ...] = (
    _a("Aggregation", 788, 7),
    _a("Compound", 399, 6),
    _a("Pathbased", 300, 3),
    _a("Spiral", 312, 3),
    _a("Jain", 373, 2),
    _a("Flame", 240, 2),
    _a("R15", 600, 15),
    _a("Asymmetric", 1000, 5),
    _a("Overlap", 1000),
    _a("Skewed", 1000),
    DatasetSpec("Old Faithful", "B", 272, ("oldfaithful", "faithful"),
                ("eruptions", "eruption duration", "duration"),
                ("waiting", "waiting time"), ref_k=2),
    DatasetSpec("Mall Customers", "B", 200, ("mallcustomers", "mall"),
                ("annual income",), ("spending score",), ref_k=5),
    DatasetSpec("Iris", "B", 150, ("iris",),
                ("petal length",), ("petal width",), fallback_idx=(2, 3), ref_k=3),
    DatasetSpec("Seeds", "B", 210, ("seeds",),
                ("kernel length", "length of kernel"), ("kernel width", "width of kernel"),
                fallback_idx=(3, 4), ref_k=3),
    DatasetSpec("Wholesale Customers", "B", 440, ("wholesale",),
                ("milk",), ("grocery",)),
    DatasetSpec("Facebook Metrics", "B", 500, ("facebook",),
                ("lifetime post total reach",), ("lifetime engaged users",)),
    DatasetSpec("Raisin", "B", 900, ("raisin",),
                ("area",), ("perimeter",), ref_k=2),
    DatasetSpec("Banknote Authentication", "B", 1372, ("banknote",),
                ("variance",), ("skewness",), fallback_idx=(0, 1), ref_k=2),
)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def identify_dataset(stem: str) -> DatasetSpec | None:
    """Dosya adından (uzantısız) veri kümesi kaydını bulur."""
    n = _norm(stem)

    for spec in ALL_SPECS:
        if any(alias in n for alias in spec.aliases):
            return spec

    return None


def _match_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    norm = {c: _norm(c) for c in columns}

    for cand in candidates:
        w = _norm(cand)

        for c, n in norm.items():
            if n == w:
                return c

    for cand in candidates:
        w = _norm(cand)

        for c, n in norm.items():
            if w in n:
                return c

    return None


def suggest_columns(df: pd.DataFrame, stem: str = "") -> tuple[str, str]:
    """Varsayılan (X, Y) sütunları: B grubunda ödevin istediği özellikler,
    aksi halde ilk iki sayısal sütun."""
    nums = numeric_columns(df)
    spec = identify_dataset(stem)

    if spec is not None and spec.group == "B":
        xc = _match_column(nums, spec.x_names)
        yc = _match_column(nums, spec.y_names)

        if xc and yc and xc != yc:
            return xc, yc
        
        if spec.fallback_idx and max(spec.fallback_idx) < df.shape[1]:
            xc, yc = (df.columns[i] for i in spec.fallback_idx)
            
            if xc in nums and yc in nums:
                return xc, yc

    if len(nums) < 2:
        raise ValueError("En az iki sayısal sütun gerekli.")
        
    return nums[0], nums[1]
