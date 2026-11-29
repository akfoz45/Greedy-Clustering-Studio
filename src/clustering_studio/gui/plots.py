"""Matplotlib şekilleri (Qt'den bağımsız; test edilebilir).

Üç görünüm: 1) orijinal veri, 2) kümeleme sonucu, 3) greedy grafın kenarları.
"""

from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..core import KruskalResult

TITLES = ("1) Orijinal veri", "2) Kümeleme sonucu", "3) Graf: Kruskal kenarları")


def cluster_colors(k: int) -> np.ndarray:
    """k küme için (k, 4) RGBA renk dizisi."""
    if k <= 10:
        cols = [to_rgba(c) for c in matplotlib.colormaps["tab10"].colors[:k]]
    elif k <= 20:
        cols = [to_rgba(c) for c in matplotlib.colormaps["tab20"].colors[:k]]
    else:
        cols = list(matplotlib.colormaps["hsv"](np.linspace(0, 1, k, endpoint=False)))
    return np.array(cols)


class ClusterFigure:
    def __init__(self, figure: Figure | None = None, dark: bool = False) -> None:
        self.figure = figure or Figure(figsize=(13, 4.8), layout="constrained")
        self.dark = dark
        self.edges_visible = True
        self._edges: LineCollection | None = None
        self._labels = ("X", "Y")
        self.axes = self._rebuild()

    def _rebuild(self):
        self.figure.clear()
        self._edges = None
        bg_fig = "#111827" if self.dark else "#ffffff"
        bg_ax = "#0b1120" if self.dark else "#f8fafc"
        fg_title = "#f8fafc" if self.dark else "#0f172a"
        fg_tick = "#94a3b8" if self.dark else "#475569"
        grid_col = "#1e293b" if self.dark else "#cbd5e1"
        spine_col = "#334155" if self.dark else "#cbd5e1"

        self.figure.patch.set_facecolor(bg_fig)
        self.axes = self.figure.subplots(1, 3, sharex=True, sharey=True)
        for ax, title in zip(self.axes, TITLES):
            ax.set_facecolor(bg_ax)
            ax.set_title(title, fontsize=10, fontweight="bold", color=fg_title, pad=10)
            ax.grid(True, linestyle="--", linewidth=0.6, color=grid_col, alpha=0.85)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(spine_col)
            ax.spines["bottom"].set_color(spine_col)
            ax.tick_params(colors=fg_tick, labelsize=8)
            ax.xaxis.label.set_color(fg_tick)
            ax.yaxis.label.set_color(fg_tick)
        return self.axes

    def clear(self) -> None:
        self._rebuild()

    def _draw(self, points: np.ndarray, result: KruskalResult | None) -> None:
        ax0, ax1, ax2 = self._rebuild()
        xl, yl = self._labels
        ax0.scatter(points[:, 0], points[:, 1], s=14, c="#5b6b7f", linewidths=0, alpha=0.85)
        for ax in self.axes:
            ax.set_xlabel(xl)
        ax0.set_ylabel(yl)

        if result is None:
            for ax in (ax1, ax2):
                ax.text(0.5, 0.5, "'Kümeleri Oluştur' ile\nsonuç görünür",
                        transform=ax.transAxes, ha="center", va="center",
                        color="gray", fontsize=9)
            return

        colors = cluster_colors(result.k)
        pc = colors[result.labels]
        ax1.scatter(points[:, 0], points[:, 1], s=16, c=pc, linewidths=0)
        if result.k <= 12:
            handles = [
                Line2D([0], [0], marker="o", ls="", color=colors[g],
                       label=f"Küme {g + 1} ({result.cluster_sizes[g]})")
                for g in range(result.k)
            ]
            ax1.legend(handles=handles, fontsize=7, loc="best", frameon=True)

        ax2.scatter(points[:, 0], points[:, 1], s=10, c=pc, linewidths=0, zorder=3)
        if len(result.edges):
            segs = points[result.edges]
            ecol = colors[result.labels[result.edges[:, 0]]]
            ecol[:, 3] = 0.85
            self._edges = LineCollection(segs, colors=ecol, linewidths=0.9, zorder=2)
            self._edges.set_visible(self.edges_visible)
            ax2.add_collection(self._edges)

    def show_original(self, points: np.ndarray, xlabel: str, ylabel: str) -> None:
        self._labels = (xlabel, ylabel)
        self._draw(np.asarray(points, dtype=float), None)

    def show_result(
        self,
        points: np.ndarray,
        result: KruskalResult,
        xlabel: str | None = None,
        ylabel: str | None = None,
    ) -> None:
        if xlabel is not None and ylabel is not None:
            self._labels = (xlabel, ylabel)
        self._draw(np.asarray(points, dtype=float), result)

    def set_edges_visible(self, visible: bool) -> None:
        self.edges_visible = bool(visible)
        if self._edges is not None:
            self._edges.set_visible(self.edges_visible)


def k_effect_figure(points: np.ndarray, results: list[KruskalResult], title: str) -> Figure:
    """Farklı k değerleri için kümeleme sonuçlarını yan yana çizer."""
    ncols = min(4, len(results))
    nrows = -(-len(results) // ncols)
    fig = Figure(figsize=(3.4 * ncols, 3.2 * nrows), layout="constrained")
    axes = np.atleast_1d(fig.subplots(nrows, ncols, sharex=True, sharey=True)).ravel()
    for ax, res in zip(axes, results):
        colors = cluster_colors(res.k)
        ax.scatter(points[:, 0], points[:, 1], s=8, c=colors[res.labels], linewidths=0)
        ax.set_title(f"k = {res.k}", fontsize=9)
        ax.grid(alpha=0.25)
    for ax in axes[len(results):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=11)
    return fig
