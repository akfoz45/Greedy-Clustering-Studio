"""PySide6 ana pencere: veri yükleme, parametreler, 3 görünüm, sonuç tablosu."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import METRICS, KruskalResult, kruskal_cluster
from ..data import (
    load_table,
    numeric_columns,
    scale_points,
    select_xy,
    subsample_indices,
    suggest_columns,
)
from .plots import ClusterFigure, cluster_colors

SUBSAMPLE_SEED = 42
_INVALID_INDEX = QModelIndex()


class DataFrameModel(QAbstractTableModel):
    """DataFrame'i tablo olarak gösterir; kümeleme sonrası 'Küme' sütunu eklenir."""

    def __init__(self) -> None:
        super().__init__()
        self._df = pd.DataFrame()
        self._cluster: np.ndarray | None = None

    def set_frame(self, df: pd.DataFrame) -> None:
        self.beginResetModel()
        self._df = df
        self._cluster = None
        self.endResetModel()

    def set_clusters(self, labels_full: np.ndarray | None) -> None:
        self.beginResetModel()
        self._cluster = labels_full
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:
        if parent.isValid():
            return 0
        return self._df.shape[1] + (1 if self._cluster is not None else 0)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        r, c = index.row(), index.column()
        if c < self._df.shape[1]:
            v = self._df.iat[r, c]
            return f"{v:.6g}" if isinstance(v, float) else str(v)
        lab = int(self._cluster[r])
        return "-" if lab < 0 else str(lab + 1)

    def headerData(self, section: int, orientation: Qt.Orientation,
                   role: int = Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if section < self._df.shape[1]:
                return str(self._df.columns[section])
            return "Küme"
        return str(section + 1)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Greedy Clustering Studio — Kruskal tabanlı kümeleme")
        self.resize(1450, 840)

        self.df: pd.DataFrame | None = None
        self.stem = ""
        self.points: np.ndarray | None = None      # seçilen 2 özellik (ham değerler)
        self.used_idx: np.ndarray | None = None    # df içindeki satır konumları
        self.result: KruskalResult | None = None
        self._loading = False

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.addWidget(self._build_controls(), 0)
        root.addWidget(self._build_tabs(), 1)
        self.statusBar().showMessage("Bir veri kümesi açın (CSV/TXT).")

    def _build_controls(self) -> QGroupBox:
        box = QGroupBox("Kontrol Paneli")
        box.setFixedWidth(330)
        lay = QVBoxLayout(box)

        self.btn_open = QPushButton("Veri kümesi aç (CSV/TXT)…")
        self.btn_open.clicked.connect(self.open_file)
        self.lbl_file = QLabel("Dosya seçilmedi")
        self.lbl_file.setWordWrap(True)
        self.lbl_total = QLabel("Toplam nokta sayısı: —")
        self.lbl_total.setWordWrap(True)
        lay.addWidget(self.btn_open)
        lay.addWidget(self.lbl_file)
        lay.addWidget(self.lbl_total)

        form = QFormLayout()
        self.combo_x = QComboBox()
        self.combo_y = QComboBox()
        self.combo_metric = QComboBox()
        for name in METRICS:
            self.combo_metric.addItem(name.capitalize(), name)
        self.combo_scale = QComboBox()
        for label, key in (("Yok", "none"), ("Min-Max [0,1]", "minmax"), ("Z-score", "zscore")):
            self.combo_scale.addItem(label, key)
        self.spin_k = QSpinBox()
        self.spin_k.setRange(1, 100000)
        self.spin_k.setValue(3)
        form.addRow("X özelliği:", self.combo_x)
        form.addRow("Y özelliği:", self.combo_y)
        form.addRow("Uzaklık metriği:", self.combo_metric)
        form.addRow("Ölçekleme:", self.combo_scale)
        form.addRow("Küme sayısı (k):", self.spin_k)
        lay.addLayout(form)

        self.chk_sub = QCheckBox(f"Büyük veride sabit alt örnekle (tohum {SUBSAMPLE_SEED})")
        self.chk_sub.setChecked(True)
        self.chk_sub.setToolTip("Nokta sayısı üst sınırı aşarsa rastgele ama tekrarlanabilir "
                                "bir alt küme kullanılır.")
        self.spin_max = QSpinBox()
        self.spin_max.setRange(100, 5000)
        self.spin_max.setSingleStep(100)
        self.spin_max.setValue(1000)
        sub_form = QFormLayout()
        sub_form.addRow("En çok nokta:", self.spin_max)
        lay.addWidget(self.chk_sub)
        lay.addLayout(sub_form)

        self.btn_run = QPushButton("Kümeleri Oluştur")
        self.btn_run.setEnabled(False)
        self.btn_run.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_run.clicked.connect(self.run_clustering)
        self.chk_edges = QCheckBox("Graf kenarlarını göster")
        self.chk_edges.setChecked(True)
        self.btn_export = QPushButton("Küme üyeliklerini CSV kaydet…")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_memberships)
        lay.addSpacing(8)
        lay.addWidget(self.btn_run)
        lay.addWidget(self.chk_edges)
        lay.addWidget(self.btn_export)
        lay.addStretch(1)

        note = QLabel("Not: Ölçekleme yalnızca kümelemeye uygulanır; grafikler seçilen "
                      "özelliklerin ham değerleriyle çizilir.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 11px;")
        lay.addWidget(note)

        self.combo_x.currentIndexChanged.connect(self._on_selection_changed)
        self.combo_y.currentIndexChanged.connect(self._on_selection_changed)
        self.chk_sub.toggled.connect(self._on_selection_changed)
        self.spin_max.editingFinished.connect(self._on_selection_changed)
        self.chk_edges.toggled.connect(self._toggle_edges)
        return box

    def _build_tabs(self) -> QTabWidget:
        tabs = QTabWidget()

        # --- Görselleştirme sekmesi
        viz = QWidget()
        vlay = QVBoxLayout(viz)
        self.cf = ClusterFigure()
        self.canvas = FigureCanvasQTAgg(self.cf.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        vlay.addWidget(self.toolbar)
        vlay.addWidget(self.canvas, 1)

        stats = QGridLayout()
        self.stat_labels: dict[str, QLabel] = {}
        for col, key in enumerate(("NOKTA SAYISI", "KÜME SAYISI", "SEÇİLEN KENAR",
                                   "ÇALIŞMA SÜRESİ")):
            cap = QLabel(key)
            cap.setStyleSheet("color: gray; font-size: 10px;")
            val = QLabel("—")
            val.setStyleSheet("font-size: 18px; font-weight: bold;")
            stats.addWidget(cap, 0, col)
            stats.addWidget(val, 1, col)
            self.stat_labels[key] = val
        vlay.addLayout(stats)

        self.cluster_table = QTableWidget(0, 3)
        self.cluster_table.setHorizontalHeaderLabels(["Küme", "Nokta sayısı", "Renk"])
        self.cluster_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.cluster_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cluster_table.setMaximumHeight(170)
        vlay.addWidget(self.cluster_table)
        tabs.addTab(viz, "Görselleştirme")

        # --- Veri tablosu sekmesi
        self.model = DataFrameModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setAlternatingRowColors(True)
        tabs.addTab(self.table, "Veri tablosu")
        return tabs

    # ------------------------------------------------------------- yükleme
    def open_file(self) -> None:
        start = Path.cwd() / "datasets"
        path, _ = QFileDialog.getOpenFileName(
            self, "Veri kümesi seç", str(start if start.exists() else Path.cwd()),
            "Veri dosyaları (*.csv *.txt *.tsv *.dat);;Tüm dosyalar (*)")
        if not path:
            return
        try:
            df = load_table(path)
            nums = numeric_columns(df)
            if len(nums) < 2:
                raise ValueError("Dosyada en az iki sayısal sütun olmalı.")
            xcol, ycol = suggest_columns(df, Path(path).stem)
        except Exception as exc: # noqa: BLE001 # kullanıcıya göster, uygulamayı düşürme
            QMessageBox.critical(self, "Dosya yüklenemedi", str(exc))
            return

        self._loading = True
        try:
            self.df = df
            self.stem = Path(path).stem
            self.model.set_frame(df)
            for combo in (self.combo_x, self.combo_y):
                combo.clear()
                combo.addItems(nums)
            self.combo_x.setCurrentText(xcol)
            self.combo_y.setCurrentText(ycol)
        finally:
            self._loading = False

        cols = ", ".join(map(str, df.columns))
        self.lbl_file.setText(f"Dosya: {Path(path).name}\nSütunlar: {cols}")
        self.table.resizeColumnsToContents()
        self._prepare_points()

    def _on_selection_changed(self, *_args) -> None:
        if self.df is None or self._loading:
            return
        self._prepare_points()

    def _prepare_points(self) -> None:
        """Seçilen iki özelliği ve (varsa) alt örneklemi hazırlar, orijinal veriyi çizer."""
        assert self.df is not None
        self.result = None
        self.btn_export.setEnabled(False)
        self.model.set_clusters(None)
        self._clear_stats()

        xcol, ycol = self.combo_x.currentText(), self.combo_y.currentText()
        if not xcol or xcol == ycol:
            self.points = self.used_idx = None
            self.btn_run.setEnabled(False)
            self.cf.clear()
            self._redraw()
            self.statusBar().showMessage("X ve Y için farklı iki özellik seçin.")
            return

        pts, idx = select_xy(self.df, xcol, ycol)
        valid = len(pts)
        if valid == 0:
            self.points = self.used_idx = None
            self.btn_run.setEnabled(False)
            self.cf.clear()
            self._redraw()
            self.statusBar().showMessage("Seçilen sütunlarda geçerli nokta yok.")
            return

        if self.chk_sub.isChecked():
            sel = subsample_indices(valid, self.spin_max.value(), SUBSAMPLE_SEED)
            pts, idx = pts[sel], idx[sel]

        self.points, self.used_idx = pts, idx
        self.lbl_total.setText(
            f"Toplam nokta sayısı: {len(self.df)}  (geçerli: {valid}, kullanılan: {len(pts)})")
        self.spin_k.setMaximum(max(1, len(pts)))
        self.btn_run.setEnabled(True)
        self.cf.show_original(pts, xcol, ycol)
        self._redraw()
        self.statusBar().showMessage(
            f"{len(pts)} nokta hazır. k ve metriği seçip 'Kümeleri Oluştur'a basın.")

    # ------------------------------------------------------------ kümeleme
    def run_clustering(self) -> None:
        if self.points is None or self.used_idx is None:
            return
        k = self.spin_k.value()
        metric = self.combo_metric.currentData()
        scaling = self.combo_scale.currentData()

        data = scale_points(self.points, scaling)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = kruskal_cluster(data, k, metric)  # res.elapsed: yalnızca algoritma süresi
        except Exception as exc: # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Kümeleme hatası", str(exc))
            return
        QApplication.restoreOverrideCursor()

        self.result = res
        self.cf.set_edges_visible(self.chk_edges.isChecked())
        self.cf.show_result(self.points, res)
        self._redraw()
        self._show_stats(res)

        full = np.full(len(self.df), -1, dtype=int)
        full[self.used_idx] = res.labels
        self.model.set_clusters(full)
        self.btn_export.setEnabled(True)
        self.statusBar().showMessage(
            f"k={res.k}, metrik={res.metric}, ölçekleme={scaling}: "
            f"{res.elapsed * 1000:.1f} ms")

    def _show_stats(self, res: KruskalResult) -> None:
        self.stat_labels["NOKTA SAYISI"].setText(str(res.n))
        self.stat_labels["KÜME SAYISI"].setText(str(res.k))
        self.stat_labels["SEÇİLEN KENAR"].setText(str(len(res.edges)))
        self.stat_labels["ÇALIŞMA SÜRESİ"].setText(f"{res.elapsed * 1000:.1f} ms")

        colors = cluster_colors(res.k)
        self.cluster_table.setRowCount(res.k)
        for g in range(res.k):
            self.cluster_table.setItem(g, 0, QTableWidgetItem(f"Küme {g + 1}"))
            self.cluster_table.setItem(g, 1, QTableWidgetItem(str(int(res.cluster_sizes[g]))))
            swatch = QTableWidgetItem("")
            r, gr, b, _ = colors[g]
            swatch.setBackground(QColor.fromRgbF(float(r), float(gr), float(b)))
            self.cluster_table.setItem(g, 2, swatch)

    def _clear_stats(self) -> None:
        for lbl in self.stat_labels.values():
            lbl.setText("—")
        self.cluster_table.setRowCount(0)

    # ------------------------------------------------------------- yardımcı
    def _toggle_edges(self, visible: bool) -> None:
        self.cf.set_edges_visible(visible)
        self.canvas.draw_idle()

    def _redraw(self) -> None:
        self.canvas.draw_idle()
        self.toolbar.update()

    def export_memberships(self) -> None:
        if self.result is None or self.df is None or self.used_idx is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Küme üyeliklerini kaydet", f"{self.stem}_k{self.result.k}.csv",
            "CSV (*.csv)")
        if not path:
            return
        xcol, ycol = self.combo_x.currentText(), self.combo_y.currentText()
        out = pd.DataFrame({
            "satir": self.used_idx + 1,
            xcol: self.points[:, 0],
            ycol: self.points[:, 1],
            "kume": self.result.labels + 1,
        })
        try:
            out.to_csv(path, index=False)
        except OSError as exc:
            QMessageBox.critical(self, "Kaydedilemedi", str(exc))
            return
        self.statusBar().showMessage(f"Kaydedildi: {path}")


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()
