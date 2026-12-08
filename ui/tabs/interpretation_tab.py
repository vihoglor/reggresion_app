from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QHeaderView, QPlainTextEdit, QPushButton, QMessageBox
from services.regression import RegressionResult, build_interpretation


class InterpretationTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.result: RegressionResult | None = None
        root = QVBoxLayout(self); root.setContentsMargins(16, 16, 16, 16); root.setSpacing(10)
        self.status = QLabel("Сначала обучите модель на вкладке «Модель»."); self.status.setObjectName("Muted"); root.addWidget(self.status)
        heading = QLabel("Коэффициенты линейной регрессии"); heading.setObjectName("SectionTitle"); root.addWidget(heading)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Фактор", "Коэффициент", "Станд. ошибка", "t-статистика", "p-value", "Нижняя 95%", "Верхняя 95%"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True); root.addWidget(self.table, 1)
        summary_title = QLabel("Автоматическое заключение"); summary_title.setObjectName("SectionTitle"); root.addWidget(summary_title)
        self.summary = QPlainTextEdit(); self.summary.setReadOnly(True); root.addWidget(self.summary, 2)
        self.save_button = QPushButton("Сохранить заключение в файл")
        self.save_button.clicked.connect(self._save); root.addWidget(self.save_button, alignment=Qt.AlignmentFlag.AlignRight)

    def set_result(self, result: RegressionResult | None):
        self.result = result
        self.table.setRowCount(0); self.summary.clear()
        if result is None:
            self.status.setText("Сначала обучите модель на вкладке «Модель»."); return
        self.status.setText(f"Целевая переменная: {result.target}.")
        self.table.setRowCount(len(result.coefficients))
        for row_idx, (_, row) in enumerate(result.coefficients.iterrows()):
            for col_idx, key in enumerate(["Фактор", "Коэффициент", "Стандартная ошибка", "t-статистика", "p-value", "Нижняя 95%", "Верхняя 95%"]):
                value = row[key]
                text = str(value) if col_idx == 0 else ("—" if value != value else f"{float(value):.5g}")
                self.table.setItem(row_idx, col_idx, QTableWidgetItem(text))
        result.summary_text = build_interpretation(result)
        self.summary.setPlainText(result.summary_text)

    def _save(self):
        if self.result is None:
            QMessageBox.information(self, "Сохранение", "Сначала обучите модель."); return
        from pathlib import Path
        path = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "interpretation.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.summary.toPlainText(), encoding="utf-8")
        QMessageBox.information(self, "Сохранение", f"Заключение сохранено:\n{path}")
