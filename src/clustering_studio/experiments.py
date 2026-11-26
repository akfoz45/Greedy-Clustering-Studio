"""Toplu deneyler: ödevin 4. bölümü için tablo ve görseller üretir.

Kullanım:
    python -m clustering_studio.experiments --data-dir datasets --out results

Üretilenler (out klasörü):
    summary.csv / summary.md   : her veri kümesi için n, metrik, k, küme boyutları, süre
    figures/<ad>_k<k>.png      : orijinal | küme | graf görünümleri
    k_effect.csv, k_effect_<ad>.png : farklı k değerlerinin etkisi
    scaling.csv, scaling.png   : nokta sayısına göre süre ve bellek
Süre ölçümüne dosya yükleme ve grafik çizimi dahil değildir.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import tracemalloc
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .core import KruskalResult, kruskal_cluster
from .data import (
    ALL_SPECS,
    DatasetSpec,
    load_table,
    scale_points,
    select_xy,
    subsample_indices,
    suggest_columns,
)
from .gui.plots import ClusterFigure, k_effect_figure

DATA_SUFFIXES = {".txt", ".csv", ".tsv", ".dat"}
DEFAULT_K = 3


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def discover(data_dir: Path) -> list[tuple[DatasetSpec, Path]]:
    """data_dir içinde kayıtlı veri kümelerine ait dosyaları bulur (kayıt sırasıyla)."""
    files = sorted(p for p in data_dir.glob("*") if p.suffix.lower() in DATA_SUFFIXES)
    found = []
    for spec in ALL_SPECS:
        for p in files:
            if any(alias in _norm(p.stem) for alias in spec.aliases):
                found.append((spec, p))
                break
    return found


def prepare(path: Path, scaling: str, max_points: int, seed: int):
    """Dosyayı yükler; (ham_noktalar, ölçekli_noktalar, xcol, ycol, geçerli_n) döndürür."""
    df = load_table(path)
    xcol, ycol = suggest_columns(df, path.stem)
    pts, _ = select_xy(df, xcol, ycol)
    valid = len(pts)
    pts = pts[subsample_indices(valid, max_points, seed)]
    return pts, scale_points(pts, scaling), xcol, ycol, valid


def _median_run(data: np.ndarray, k: int, metric: str, repeats: int) -> KruskalResult:
    runs = [kruskal_cluster(data, k, metric) for _ in range(repeats)]
    runs.sort(key=lambda r: r.elapsed)
    return runs[len(runs) // 2]


def _sizes(res: KruskalResult) -> str:
    return "/".join(str(int(s)) for s in sorted(res.cluster_sizes, reverse=True))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _write_md(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(data_dir: Path, out_dir: Path, metric: str = "euclidean", repeats: int = 3,
            max_points: int = 1000, seed: int = 42, scale_a: str = "none",
            scale_b: str = "zscore", k_values: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10),
            k_effect_names: tuple[str, ...] = ("Aggregation", "Compound", "Spiral"),
            sizes: tuple[int, ...] = (100, 250, 500, 1000)) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    found = discover(data_dir)
    if not found:
        print(f"[!] {data_dir} içinde tanınan veri kümesi bulunamadı (bkz. datasets/README.md).")
        return {"found": 0}

    # 1) Ana tablo: her veri kümesi için bir çalıştırma
    summary = []
    loaded: dict[str, tuple[np.ndarray, np.ndarray, str, str, int, DatasetSpec]] = {}
    for spec, path in found:
        scaling = scale_b if spec.group == "B" else scale_a
        raw, data, xcol, ycol, valid = prepare(path, scaling, max_points, seed)
        loaded[spec.name] = (raw, data, xcol, ycol, valid, spec)
        k = spec.ref_k or DEFAULT_K
        res = _median_run(data, k, metric, repeats)
        summary.append({
            "veri_kumesi": spec.name, "grup": spec.group, "dosya": path.name,
            "nokta_sayisi": len(raw), "ozellikler": f"{xcol} / {ycol}",
            "algoritma": "Kruskal", "metrik": metric, "olcekleme": scaling, "k": k,
            "kume_boyutlari": _sizes(res), "secilen_kenar": len(res.edges),
            "sure_ms": round(res.elapsed * 1000, 2),
        })
        cf = ClusterFigure()
        cf.show_result(raw, res, xlabel=xcol, ylabel=ycol)
        cf.figure.suptitle(f"{spec.name}  (n={len(raw)}, k={k}, {metric}, ölçekleme={scaling})",
                           fontsize=11)
        cf.figure.savefig(fig_dir / f"{_norm(spec.name)}_k{k}.png", dpi=110)
        print(f"  {spec.name:<26} n={len(raw):<5} k={k:<3} {res.elapsed * 1000:8.1f} ms")
    _write_csv(out_dir / "summary.csv", summary)
    _write_md(out_dir / "summary.md", summary)

    # 2) k etkisi (en az 3 veri kümesi)
    k_rows = []
    chosen = [n for n in k_effect_names if n in loaded]
    chosen += [n for n in loaded if n not in chosen]  # en az 3 veri kümesine tamamla
    for name in chosen[:3]:
        raw, data, *_rest, spec = loaded[name]
        ks = [k for k in k_values if k <= len(raw)]
        results = [kruskal_cluster(data, k, metric) for k in ks]
        for r in results:
            k_rows.append({"veri_kumesi": name, "k": r.k, "kume_boyutlari": _sizes(r),
                           "sure_ms": round(r.elapsed * 1000, 2)})
        k_effect_figure(raw, results, f"{name}: k etkisi ({metric})").savefig(
            out_dir / f"k_effect_{_norm(name)}.png", dpi=110)
    _write_csv(out_dir / "k_effect.csv", k_rows)

    # 3) Nokta sayısına göre süre ve bellek (en büyük 3 veri kümesi)
    scaling_rows = []
    path_map = {s.name: p for s, p in found}
    candidates = sorted(loaded.items(), key=lambda kv: kv[1][4], reverse=True)[:3]
    for name, (_raw, _data, xcol, ycol, valid, spec) in candidates:
        df_pts, _ = select_xy(load_table(path_map[name]), xcol, ycol)
        scale = scale_b if spec.group == "B" else scale_a
        k = spec.ref_k or DEFAULT_K
        for n in sizes:
            if n > valid:
                continue
            sub = scale_points(df_pts[subsample_indices(valid, n, seed)], scale)
            times = [kruskal_cluster(sub, k, metric).elapsed for _ in range(max(repeats, 5))]
            tracemalloc.start()
            kruskal_cluster(sub, k, metric)
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            m = n * (n - 1) // 2
            scaling_rows.append({
                "veri_kumesi": name,
                "n": n,
                "kenar_sayisi_m": m,
                "k": k,
                "medyan_sure_ms": round(statistics.median(times) * 1000, 2),
                "tepe_bellek_MB": round(peak / 1e6, 2),
            })
    _write_csv(out_dir / "scaling.csv", scaling_rows)
    if len(scaling_rows) >= 2:
        _scaling_plot(scaling_rows, out_dir / "scaling.png")

    print(f"Tamamlandı: {len(found)} veri kümesi -> {out_dir}")
    return {"found": len(found), "summary": summary, "k_effect": k_rows,
            "scaling": scaling_rows}


def _scaling_plot(rows: list[dict], path: Path) -> None:
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["veri_kumesi"], []).append(r)

    fig = Figure(figsize=(6.2, 4.2), layout="constrained")
    ax = fig.subplots()
    max_n, max_t = 0.0, 0.0
    all_n: set[float] = set()

    for name, grp in by_name.items():
        grp.sort(key=lambda r: r["n"])
        n = np.array([r["n"] for r in grp], dtype=float)
        t = np.array([r["medyan_sure_ms"] for r in grp], dtype=float)
        ax.loglog(n, t, "o-", label=name)
        all_n.update(n.tolist())
        if n[-1] > max_n or (n[-1] == max_n and t[-1] > max_t):
            max_n, max_t = float(n[-1]), float(t[-1])

    ns = np.array(sorted(all_n), dtype=float)
    if len(ns) >= 2 and max_n > 1:
        ref = ns**2 * np.log2(ns)
        ref = ref * (max_t / (max_n**2 * np.log2(max_n)))
        ax.loglog(ns, ref, "--", color="gray", label=r"$c \cdot n^2 \log n$ (referans)")

    ax.set_xlabel("nokta sayısı n")
    ax.set_ylabel("medyan süre (ms)")
    ax.set_title("Ölçeklenme: Nokta Sayısına Göre Çalışma Süresi")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=120)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kruskal kümeleme deneyleri")
    ap.add_argument("--data-dir", type=Path, default=Path("datasets"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--metric", default="euclidean",
                    choices=["euclidean", "manhattan", "chebyshev"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-points", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scale-a", default="none", choices=["none", "minmax", "zscore"])
    ap.add_argument("--scale-b", default="zscore", choices=["none", "minmax", "zscore"])
    a = ap.parse_args(argv)
    run_all(a.data_dir, a.out, a.metric, a.repeats, a.max_points, a.seed, a.scale_a, a.scale_b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
