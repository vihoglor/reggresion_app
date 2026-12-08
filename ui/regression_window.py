from __future__ import annotations

from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QLabel, QTabWidget, QFrame
from database.db import Database
from services.dataset_service import DatasetService
from ui.tabs.eda_tab import EdaTab
from ui.tabs.factors_tab import FactorsTab
from ui.tabs.model_tab import ModelTab
from ui.tabs.evaluation_tab import EvaluationTab
from ui.tabs.interpretation_tab import InterpretationTab


class RegressionWindow(QMainWindow):
    def __init__(self, dataframe: pd.DataFrame, dataset_name: str, target: str,
                 task_id: int, version_id: int, feature_ids: dict[str, int],
                 database: Database, service: DatasetService, project_root: str | Path,
                 version_name: str = "Исходная версия", parent=None):
        super().__init__(parent)
        self.dataframe = dataframe.copy(deep=True)
        self.dataset_name = dataset_name; self.target = target
        self.task_id = task_id; self.version_id = version_id
        self.version_name = version_name; self.project_root = Path(project_root)
        self.setWindowTitle("Мой вариант — решение задачи регрессии")
        self.resize(1320, 900); self.setMinimumSize(1000, 700)
        central = QWidget(); root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14); root.setSpacing(10)
        header = QFrame(); header.setObjectName("Card"); header_layout = QVBoxLayout(header)
        title = QLabel("Решение задачи регрессии"); title.setObjectName("Title")
        self.subtitle = QLabel(); self.subtitle.setObjectName("Muted")
        header_layout.addWidget(title); header_layout.addWidget(self.subtitle); root.addWidget(header)
        self._refresh_header()
        self.tabs = QTabWidget()
        self.eda_tab = EdaTab(dataframe=self.dataframe, target=target, database=database,
            service=service, task_id=task_id, version_id=version_id, version_name=version_name,
            feature_ids=feature_ids, project_root=project_root)
        self.factor_tab = FactorsTab(dataframe=self.dataframe, target=target, database=database,
            service=service, task_id=task_id, version_id=version_id, version_name=version_name,
            project_root=project_root)
        self.model_tab = ModelTab(self.dataframe, target, database, service, task_id, version_id, project_root)
        self.evaluation_tab = EvaluationTab(self.dataframe, project_root, database)
        self.interpretation_tab = InterpretationTab()
        self.model_tab.model_trained.connect(self._on_model_trained)
        self.factor_tab.selection_saved.connect(self.model_tab.apply_factor_selection)
        self.eda_tab.version_changed.connect(self._on_version_changed)
        self.tabs.addTab(self.eda_tab, "ИАД")
        self.tabs.addTab(self.factor_tab, "Факторы и гипотезы")
        self.tabs.addTab(self.model_tab, "Модель")
        self.tabs.addTab(self.evaluation_tab, "Оценка")
        self.tabs.addTab(self.interpretation_tab, "Интерпретация")
        root.addWidget(self.tabs, 1); self.setCentralWidget(central)

    def _refresh_header(self):
        self.subtitle.setText(f"Датасет: {self.dataset_name}   •   Цель: {self.target}   •   "
            f"Объектов: {len(self.dataframe):,}   •   Версия: {self.version_name}".replace(",", " "))

    def _on_model_trained(self, result):
        self.evaluation_tab.set_result(result)
        self.interpretation_tab.set_result(result)

    def _on_version_changed(self, dataframe: pd.DataFrame, version_id: int, version_name: str):
        self.dataframe = dataframe.copy(deep=True)
        self.version_id = version_id; self.version_name = version_name
        self._refresh_header()
        self.factor_tab.set_context(self.dataframe, version_id, version_name)
        self.model_tab.set_context(self.dataframe, version_id)
        self.evaluation_tab.set_context(self.dataframe)
        self.interpretation_tab.set_result(None)
