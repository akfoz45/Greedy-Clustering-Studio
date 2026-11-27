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
    QFrame,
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

APP_STYLESHEET = """
QMainWindow, QWidget#CentralWidget {
    background-color: #f1f5f9;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
    color: #0f172a;
}
QFrame#TopBar {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
}
QLabel#AppTitle {
    color: #0f172a;
    font-size: 16px;
    font-weight: 700;
}
QLabel#AppSubtitle {
    background-color: #f0fdfa;
    color: #0f766e;
    border: 1px solid #99f6e4;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 700;
}
QFrame#Card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
}
QFrame#KpiCard {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #0d9488;
    border-radius: 10px;
}
QLabel#KpiTitle {
    color: #64748b;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
}
QLabel#KpiValue {
    color: #0f172a;
    font-size: 20px;
    font-weight: 800;
}
QLabel#SectionTitle {
    font-size: 11px;
    font-weight: 700;
    color: #0d9488;
    letter-spacing: 1px;
    padding-top: 4px;
}
QLabel#FilePill {
    background-color: #f8fafc;
    color: #334155;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
    color: #1e293b;
}
QPushButton:hover {
    background-color: #f8fafc;
    border-color: #94a3b8;
}
QPushButton:disabled {
    background-color: #f8fafc;
    color: #94a3b8;
    border-color: #e2e8f0;
}
QPushButton#PrimaryButton {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0d9488, stop:1 #0284c7);
    color: #ffffff;
    border: none;
    padding: 11px 16px;
    font-size: 13px;
    font-weight: 700;
}
QPushButton#PrimaryButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0f766e, stop:1 #0369a1);
}
QPushButton#PrimaryButton:disabled {
    background: #cbd5e1;
    color: #64748b;
}
QComboBox, QSpinBox {
    background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 5px 10px;
    min-height: 22px;
}
QComboBox:focus, QSpinBox:focus {
    border-color: #0d9488;
    background-color: #ffffff;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    selection-background-color: #ccfbf1;
    selection-color: #0f172a;
    border: 1px solid #cbd5e1;
}
QCheckBox {
    spacing: 8px;
    color: #334155;
}
QTabWidget::pane {
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    background-color: #ffffff;
    top: -1px;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #475569;
    padding: 9px 20px;
    margin-right: 6px;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #0d9488;
}
QTableView, QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    color: #1e293b;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    gridline-color: #f1f5f9;
    selection-background-color: #ccfbf1;
    selection-color: #0f172a;
}
QHeaderView::section {
    background-color: #f8fafc;
    color: #475569;
    font-weight: 700;
    font-size: 11px;
    border: none;
    border-bottom: 1px solid #e2e8f0;
    padding: 7px;
}
QToolBar {
    background-color: #ffffff;
    border: none;
    spacing: 4px;
}
QStatusBar {
    background-color: #ffffff;
    border-top: 1px solid #e2e8f0;
    color: #475569;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: #f1f5f9;
    width: 10px;
    height: 10px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #cbd5e1;
    border-radius: 5px;
}
"""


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
        self.resize(1450, 860)

        self.df: pd.DataFrame | None = None
        self.stem = ""
        self.points: np.ndarray | None = None      # seçilen 2 özellik (ham değerler)
        self.used_idx: np.ndarray | None = None    # df içindeki satır konumları
        self.result: KruskalResult | None = None
        self._loading = False

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.setStyleSheet(APP_STYLESHEET)
        central = QWidget()
        central.setObjectName("CentralWidget")
        self.setCentralWidget(central)

        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Üst başlık çubuğu
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(52)
        tlay = QHBoxLayout(topbar)
        tlay.setContentsMargins(20, 0, 20, 0)
        title = QLabel("●  Greedy Clustering Studio")
        title.setObjectName("AppTitle")
        subtitle = QLabel("KRUSKAL  •  SINGLE-LINKAGE")
        subtitle.setObjectName("AppSubtitle")
        tlay.addWidget(title)
        tlay.addStretch(1)
        tlay.addWidget(subtitle)
        outer.addWidget(topbar)

        # Ana içerik alanı
        body = QHBoxLayout()
        body.setContentsMargins(16, 16, 16, 16)
        body.setSpacing(16)
        body.addWidget(self._build_controls(), 0)
        body.addWidget(self._build_tabs(), 1)
        outer.addLayout(body, 1)

        self.statusBar().showMessage("Bir veri kümesi açın (CSV/TXT).")

    def _build_controls(self) -> QFrame:
        box = QFrame()
        box.setObjectName("Card")
        box.setFixedWidth(330)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        hdr = QLabel("KONTROL PANELİ")
        hdr.setObjectName("SectionTitle")
        lay.addWidget(hdr)

        self.btn_open = QPushButton("Veri kümesi aç (CSV/TXT)…")
        self.btn_open.clicked.connect(self.open_file)
        self.lbl_file = QLabel("Dosya seçilmedi")
        self.lbl_file.setObjectName("FilePill")
        self.lbl_file.setWordWrap(True)
        self.lbl_total = QLabel("Toplam nokta sayısı: —")
        self.lbl_total.setWordWrap(True)
        lay.addWidget(self.btn_open)
        lay.addWidget(self.lbl_file)
        lay.addWidget(self.lbl_total)

        form = QFormLayout()
        form.setSpacing(8)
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
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.setEnabled(False)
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
        note.setStyleSheet("color: #64748b; font-size: 11px;")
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
        vlay.setContentsMargins(14, 14, 14, 14)
        vlay.setSpacing(12)

        # KPI Kartları
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.stat_labels: dict[str, QLabel] = {}
        for key in ("NOKTA SAYISI", "KÜME SAYISI", "SEÇİLEN KENAR", "ÇALIŞMA SÜRESİ"):
            card = QFrame()
            card.setObjectName("KpiCard")
            clay = QVBoxLayout(card)
            clay.setContentsMargins(14, 10, 14, 10)
            clay.setSpacing(2)
            cap = QLabel(key)
            cap.setObjectName("KpiTitle")
            val = QLabel("—")
            val.setObjectName("KpiValue")
            clay.addWidget(cap)
            clay.addWidget(val)
            kpi_row.addWidget(card)
            self.stat_labels[key] = val
        vlay.addLayout(kpi_row)

        # Grafik alanı (koyu tema)
        self.cf = ClusterFigure(dark=False)
        self.canvas = FigureCanvasQTAgg(self.cf.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        vlay.addWidget(self.toolbar)
        vlay.addWidget(self.canvas, 1)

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
        except Exception as exc:  # noqa: BLE001  # kullanıcıya göster, uygulamayı düşürme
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
        except Exception as exc:  # noqa: BLE001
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