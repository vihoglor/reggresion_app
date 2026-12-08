from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QPushButton,
    QSpinBox, QDoubleSpinBox, QMessageBox, QPlainTextEdit, QFormLayout)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from services.regression import RegressionResult, run_bootstrap, save_result_summary, persist_bootstrap_result
from database.db import Database


class BootstrapWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, dataframe, result, repetitions, confidence):
        super().__init__()
        self.dataframe = dataframe.copy(deep=True)
        self.result = result
        self.repetitions = repetitions
        self.confidence = confidence

    def run(self):
        try:
            self.completed.emit(run_bootstrap(self.dataframe, self.result, self.repetitions, self.confidence))
        except Exception as exc:
            self.failed.emit(str(exc))


class EvaluationTab(QWidget):
    def __init__(self, dataframe: pd.DataFrame, project_root: str | Path, database: Database | None = None, parent=None):
        super().__init__(parent)
        self.df = dataframe.copy(deep=True)
        self.project_root = Path(project_root)
        self.database = database
        self.result: RegressionResult | None = None
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self); root.setContentsMargins(16, 16, 16, 16); root.setSpacing(8)
        self.status = QLabel("Сначала обучите модель на вкладке «Модель»."); self.status.setObjectName("Muted")
        root.addWidget(self.status)
        top = QHBoxLayout(); top.addWidget(QLabel("Выборка:"))
        self.sample_combo = QComboBox(); self.sample_combo.addItems(["Тестовая", "Валидационная", "Обучающая"])
        self.sample_combo.currentTextChanged.connect(self._refresh)
        top.addWidget(self.sample_combo); top.addStretch(1)
        root.addLayout(top)
        self.metrics_table = QTableWidget(0, 2); self.metrics_table.setHorizontalHeaderLabels(["Метрика", "Значение"])
        self.metrics_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.metrics_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.metrics_table.setMaximumHeight(190); root.addWidget(self.metrics_table)
        self.figure = Figure(figsize=(8, 3.2)); self.canvas = FigureCanvas(self.figure); root.addWidget(self.canvas, 1)
        card = QFrame(); card.setObjectName("Card"); layout = QVBoxLayout(card)
        title = QLabel("Bootstrap: доверительные интервалы"); title.setObjectName("SectionTitle"); layout.addWidget(title)
        controls = QHBoxLayout(); form = QFormLayout()
        self.repetitions = QSpinBox(); self.repetitions.setRange(50, 2000); self.repetitions.setValue(200); self.repetitions.setSingleStep(50)
        self.confidence = QDoubleSpinBox(); self.confidence.setRange(0.80, 0.99); self.confidence.setSingleStep(0.01); self.confidence.setValue(0.95); self.confidence.setDecimals(2)
        form.addRow("Повторений:", self.repetitions); form.addRow("Доверительная вероятность:", self.confidence)
        controls.addLayout(form); controls.addStretch(1)
        self.bootstrap_button = QPushButton("Рассчитать интервалы"); self.bootstrap_button.setObjectName("PrimaryButton")
        self.bootstrap_button.clicked.connect(self._bootstrap); controls.addWidget(self.bootstrap_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(controls)
        self.bootstrap_output = QPlainTextEdit(); self.bootstrap_output.setReadOnly(True); self.bootstrap_output.setMaximumHeight(150)
        layout.addWidget(self.bootstrap_output); root.addWidget(card)

    def set_result(self, result: RegressionResult | None):
        self.result = result
        self.bootstrap_output.clear()
        if result is None:
            self.status.setText("Сначала обучите модель на вкладке «Модель».")
            self.metrics_table.setRowCount(0); self.figure.clear(); self.canvas.draw_idle(); return
        self.status.setText(f"Результаты модели для цели «{result.target}». Выберите выборку для просмотра метрик и графика.")
        self._refresh()

    def _refresh(self, *_):
        if self.result is None: return
        name = self.sample_combo.currentText()
        metrics = self.result.metrics[name]
        self.metrics_table.setRowCount(len(metrics))
        for row, (metric, value) in enumerate(metrics.items()):
            self.metrics_table.setItem(row, 0, QTableWidgetItem(metric))
            self.metrics_table.setItem(row, 1, QTableWidgetItem("—" if not np.isfinite(value) else f"{value:.5f}"))
        actual = self.result.actuals[name]; pred = self.result.predictions[name]
        self.figure.clear(); ax = self.figure.add_subplot(111)
        ax.scatter(actual, pred, alpha=0.35, s=12, color="#4C72B0", label="Прогноз")
        low = float(min(np.min(actual), np.min(pred))); high = float(max(np.max(actual), np.max(pred)))
        ax.plot([low, high], [low, high], "--", color="#C44E52", linewidth=1.2, label="Идеальный прогноз")
        ax.set_xlabel("Фактические значения"); ax.set_ylabel("Прогноз")
        ax.set_title(f"Факт и прогноз — {name.lower()} выборка"); ax.legend(); ax.grid(alpha=0.2, color="#BDBDBD")
        self.figure.tight_layout(); self.canvas.draw_idle()

    def _bootstrap(self):
        if self.result is None:
            QMessageBox.information(self, "Bootstrap", "Сначала обучите модель."); return
        self.bootstrap_button.setEnabled(False)
        self.bootstrap_output.setPlainText("Выполняется Bootstrap в фоновом режиме. Можно продолжать работу с другими вкладками…")
        self.worker = BootstrapWorker(self.df, self.result, self.repetitions.value(), self.confidence.value())
        self.worker.completed.connect(self._bootstrap_completed)
        self.worker.failed.connect(self._bootstrap_failed)
        self.worker.start()

    def _bootstrap_completed(self, bootstrap_result):
        if self.result is None:
            self.bootstrap_button.setEnabled(True); return
        self.result.bootstrap = bootstrap_result
        lines = [f"Процентильные интервалы, доверительная вероятность {bootstrap_result['confidence']:.0%}.",
                 f"Успешных повторений: {bootstrap_result['successful']} из {bootstrap_result['repetitions']}", ""]
        for name, bounds in bootstrap_result["intervals"].items():
            lines.append(f"{name}: [{bounds['lower']:.5f}; {bounds['upper']:.5f}] (n={bounds['successful']})")
        self.bootstrap_output.setPlainText("\n".join(lines))
        try:
            save_result_summary(self.result, self.project_root)
            if self.database is not None:
                persist_bootstrap_result(self.database, self.result)
        except Exception as exc:
            QMessageBox.warning(self, "Сохранение Bootstrap", str(exc))
        self.bootstrap_button.setEnabled(True)

    def _bootstrap_failed(self, message: str):
        self.bootstrap_output.clear()
        self.bootstrap_button.setEnabled(True)
        QMessageBox.warning(self, "Ошибка Bootstrap", message)

    def set_context(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy(deep=True); self.set_result(None)
