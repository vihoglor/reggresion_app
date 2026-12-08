from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QLabel, QTabWidget, QFrame

from database.db import Database
from services.dataset_service import DatasetService
from ui.tabs.eda_tab import EdaTab
from ui.tabs.placeholder_tab import PlannedTab


class RegressionWindow(QMainWindow):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        dataset_name: str,
        target: str,
        task_id: int,
        version_id: int,
        feature_ids: dict[str, int],
        database: Database,
        service: DatasetService,
        project_root: str | Path,
        version_name: str = "Исходная версия",
        parent=None,
    ):
        super().__init__(parent)
        self.dataframe = dataframe.copy(deep=True)
        self.dataset_name = dataset_name
        self.target = target
        self.task_id = task_id
        self.version_id = version_id
        self.version_name = version_name
        self.setWindowTitle("Мой вариант — решение задачи регрессии")
        self.resize(1240, 850)
        self.setMinimumSize(980, 680)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        header = QFrame()
        header.setObjectName("Card")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(18, 14, 18, 14)
        title = QLabel("Решение задачи регрессии")
        title.setObjectName("Title")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("Muted")
        self._refresh_header()
        header_layout.addWidget(title)
        header_layout.addWidget(self.subtitle)
        root.addWidget(header)

        self.tabs = QTabWidget()
        self.eda_tab = EdaTab(
            dataframe=self.dataframe,
            target=target,
            database=database,
            service=service,
            task_id=task_id,
            version_id=version_id,
            version_name=version_name,
            feature_ids=feature_ids,
            project_root=project_root,
        )
        self.eda_tab.version_changed.connect(self._on_version_changed)
        self.tabs.addTab(self.eda_tab, "ИАД")
        self.tabs.addTab(PlannedTab("Факторы и гипотезы", "На следующем этапе здесь появятся ручной выбор факторов, сохранение формулировок H0/H1 и запуск выбранных статистических критериев."), "Факторы и гипотезы")
        self.tabs.addTab(PlannedTab("Модель", "На следующем этапе здесь появятся настройка разбиения 70/15/15, выбор факторов модели и обучение множественной линейной регрессии."), "Модель")
        self.tabs.addTab(PlannedTab("Оценка", "На следующем этапе здесь появятся прогнозы для трёх выборок, метрики MAE, MSE, RMSE, R², MAPE и Bootstrap-доверительные интервалы."), "Оценка")
        self.tabs.addTab(PlannedTab("Интерпретация", "На следующем этапе здесь появятся интерпретация коэффициентов, статистическая значимость, итоговые выводы и рекомендации."), "Интерпретация")
        root.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

    def _refresh_header(self):
        self.subtitle.setText(
            f"Датасет: {self.dataset_name}   •   Целевая переменная: {self.target}   •   "
            f"{len(self.dataframe):,} объектов   •   {self.version_name}"
            .replace(",", " ")
        )

    def _on_version_changed(self, dataframe: pd.DataFrame, version_id: int, version_name: str):
        self.dataframe = dataframe.copy(deep=True)
        self.version_id = version_id
        self.version_name = version_name
        self._refresh_header()
