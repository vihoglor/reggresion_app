from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QLabel, QTabWidget, QFrame

from ui.tabs.eda_tab import EdaTab
from ui.tabs.placeholder_tab import PlannedTab


class RegressionWindow(QMainWindow):
    def __init__(self, dataframe: pd.DataFrame, dataset_name: str, target: str,
                 task_id: int, version_name: str = "Исходная версия", parent=None):
        super().__init__(parent)
        self.dataframe = dataframe.copy(deep=False)
        self.dataset_name = dataset_name
        self.target = target
        self.task_id = task_id
        self.setWindowTitle("Мой вариант — решение задачи регрессии")
        self.resize(1180, 780)
        self.setMinimumSize(900, 620)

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
        subtitle = QLabel(f"Датасет: {dataset_name}   •   Целевая переменная: {target}   •   {len(dataframe):,} объектов   •   {version_name}".replace(",", " "))
        subtitle.setObjectName("Muted")
        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)
        root.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(EdaTab(self.dataframe, target), "ИАД")
        self.tabs.addTab(PlannedTab("Факторы и гипотезы", "На следующем этапе здесь появятся ручной выбор факторов, сохранение формулировок H0/H1 и запуск выбранных статистических критериев."), "Факторы и гипотезы")
        self.tabs.addTab(PlannedTab("Модель", "На следующем этапе здесь появятся настройка разбиения 70/15/15, выбор факторов модели и обучение множественной линейной регрессии."), "Модель")
        self.tabs.addTab(PlannedTab("Оценка", "На следующем этапе здесь появятся прогнозы для трёх выборок, метрики MAE, MSE, RMSE, R², MAPE и Bootstrap-доверительные интервалы."), "Оценка")
        self.tabs.addTab(PlannedTab("Интерпретация", "На следующем этапе здесь появятся интерпретация коэффициентов, статистическая значимость, итоговые выводы и рекомендации."), "Интерпретация")
        root.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
