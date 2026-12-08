from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame, QTableWidget, QTableWidgetItem, QHeaderView


class EdaTab(QWidget):
    """Первичный обзор данных. Инструменты управляемой обработки добавляются следующим этапом."""

    def __init__(self, dataframe: pd.DataFrame, target: str, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        summary = QFrame()
        summary.setObjectName("Card")
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(16, 14, 16, 14)
        title = QLabel("Обзор текущего датасета")
        title.setObjectName("SectionTitle")
        info = QLabel(
            f"Объектов: {len(dataframe):,}    Признаков: {len(dataframe.columns)}    "
            f"Пропусков: {int(dataframe.isna().sum().sum()):,}    "
            f"Полных дубликатов: {int(dataframe.duplicated().sum()):,}    Цель: {target}"
        .replace(",", " "))
        info.setObjectName("Muted")
        info.setWordWrap(True)
        summary_layout.addWidget(title)
        summary_layout.addWidget(info)
        root.addWidget(summary)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(14, 12, 14, 14)
        table_title = QLabel("Статистика признаков")
        table_title.setObjectName("SectionTitle")
        table_layout.addWidget(table_title)

        headers = ["Признак", "Тип", "Пропуски", "% пропусков", "Уникальные", "Минимум", "Максимум", "Среднее", "Медиана"]
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.verticalHeader().setVisible(False)
        table.setSortingEnabled(True)
        for col in range(len(headers)):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)

        for column in dataframe.columns:
            series = dataframe[column]
            count_missing = int(series.isna().sum())
            percent_missing = count_missing / max(1, len(dataframe)) * 100
            if pd.api.types.is_bool_dtype(series.dtype):
                dtype = "Логический"
            elif pd.api.types.is_datetime64_any_dtype(series.dtype):
                dtype = "Дата и время"
            elif pd.api.types.is_numeric_dtype(series.dtype):
                dtype = "Числовой"
            else:
                dtype = "Категориальный"
            clean = pd.to_numeric(series, errors="coerce") if dtype == "Числовой" else None
            values = [str(column), dtype, str(count_missing), f"{percent_missing:.2f}", str(series.nunique(dropna=True))]
            if clean is not None and clean.notna().any():
                values += [self._fmt(clean.min()), self._fmt(clean.max()), self._fmt(clean.mean()), self._fmt(clean.median())]
            else:
                values += ["—"] * 4
            row = table.rowCount()
            table.insertRow(row)
            for i, value in enumerate(values):
                item = QTableWidgetItem(value)
                if i in (2, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, i, item)
        table_layout.addWidget(table)
        root.addWidget(table_card, 1)

        note = QLabel("Это обзорный этап ИАД. Инструменты удаления пропусков, обработки дубликатов и выбросов, построения графиков и подготовки данных будут добавлены следующим этапом. Исходные данные на этой вкладке не изменяются.")
        note.setWordWrap(True)
        note.setObjectName("Muted")
        root.addWidget(note)

    @staticmethod
    def _fmt(value):
        try:
            return f"{float(value):.4g}"
        except (TypeError, ValueError):
            return "—"
