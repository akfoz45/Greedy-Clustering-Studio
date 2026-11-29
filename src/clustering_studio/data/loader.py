"""CSV/TXT veri yükleme: ayraç ve başlık satırı otomatik algılanır.

Desteklenen biçimler
    * UEF benchmark dosyaları: başlıksız, boşluk/sekme ayraçlı (x y [etiket])
    * Başlıklı CSV (virgül veya noktalı virgül), ondalık nokta ya da virgül
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import pandas as pd

_SEPARATORS = (";", ",", None)  # None: bir veya daha fazla boşluk


def _read_text(path: Path) -> str:
    raw = path.read_bytes()

    for enc in ("utf-8-sig", "cp1254"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue

    return raw.decode("latin-1", errors="replace")


def _split(line: str, sep: str | None) -> list[str]:
    return line.split(sep) if sep else line.split()


def _detect_separator(lines: list[str]) -> str | None:
    for sep in _SEPARATORS:
        counts = [len(_split(line, sep)) for line in lines]
        top = max(set(counts), key=counts.count)

        if top >= 2 and counts.count(top) >= 0.9 * len(counts):
            return sep

    return None


def _is_number(value: object) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return True  # eksik hücre başlık kanıtı sayılmaz

    try:
        float(str(value).strip().replace(",", "."))
        return True
    except ValueError:
        return False


def _has_header(raw: pd.DataFrame) -> bool:
    """Başlık satırı: ilk hücresi sayı olmayan ama altı tamamen sayısal bir sütun varsa.

    Başlıksız dosyalardaki metin sınıf sütunu (örn. 'Iris-setosa') başlık sayılmaz.
    """
    for col in raw.columns:
        first, rest = raw[col].iloc[0], raw[col].iloc[1:]

        if not _is_number(first) and all(_is_number(v) for v in rest):
            return True

    return False


def _coerce(series: pd.Series) -> pd.Series:
    """Sütun tamamen sayısal ise float'a çevirir (ondalık virgülü de dener)."""
    s = series.str.strip()
    present = s.notna().sum()
    num = pd.to_numeric(s, errors="coerce")

    if num.notna().sum() == present:
        return num.astype(float)

    alt = pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")

    if alt.notna().sum() == present:
        return alt.astype(float)

    return series


def _unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []

    for i, name in enumerate(names):
        name = name.strip() or f"col{i + 1}"

        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)

    return out


def load_table(path: str | Path) -> pd.DataFrame:
    """Dosyayı DataFrame olarak yükler. Sayısal sütunlar float olur."""
    path = Path(path)
    text = _read_text(path)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    if not lines:
        raise ValueError("Dosya boş.")

    sep = _detect_separator(lines[:50])
    try:
        raw = pd.read_csv(
            io.StringIO("\n".join(lines)),
            sep=sep if sep else r"\s+",
            header=None,
            dtype=str,
            engine="python",
            skipinitialspace=True,
        )
    except pd.errors.ParserError as exc:
        raise ValueError(f"Dosya ayrıştırılamadı: {exc}") from exc

    ncols = raw.shape[1]

    if ncols < 2:
        raise ValueError("En az iki sütun gerekli.")

    if _has_header(raw):
        names = _unique_names(["" if pd.isna(v) else str(v) for v in raw.iloc[0]])
        raw = raw.iloc[1:].reset_index(drop=True)
    elif ncols == 2:
        names = ["x", "y"]
    elif ncols == 3:
        names = ["x", "y", "label"]  # UEF: x y küme-etiketi
    else:
        names = [f"col{i + 1}" for i in range(ncols)]

    raw.columns = names
    df = pd.DataFrame({c: _coerce(raw[c]) for c in raw.columns})

    if df.empty:
        raise ValueError("Dosyada veri satırı yok.")

    df.attrs["source"] = str(path)
    
    return df


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
