from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QTableWidget,
    QTableWidgetItem, QHeaderView, QPushButton, QSpinBox, QFormLayout,
    QMessageBox, QAbstractItemView,
)

from database.db import Database
from services.dataset_service import DatasetService
from services.regression import RegressionResult, train_regression, save_result_summary, persist_regression_result


class ModelWorker(QThread):
    completed = Signal(object, int)
    failed = Signal(str)

    def __init__(self, dataframe, target, features, train_percent, validation_percent, test_percent,
                 random_state, project_root, database, task_id, version_id):
        super().__init__()
        self.dataframe = dataframe.copy(deep=True)
        self.target = target
        self.features = list(features)
        self.train_percent = train_percent
        self.validation_percent = validation_percent
        self.test_percent = test_percent
        self.random_state = random_state
        self.project_root = project_root
        self.database = database
        self.task_id = task_id
        self.version_id = version_id

    def run(self):
        try:
            result = train_regression(self.dataframe, self.target, self.features,
                self.train_percent, self.validation_percent, self.test_percent,
                self.random_state, self.project_root)
            save_result_summary(result, self.project_root)
            model_id = persist_regression_result(self.database, self.task_id, self.version_id,
                self.dataframe, result, self.random_state)
            self.completed.emit(result, model_id)
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelTab(QWidget):
    model_trained = Signal(object)

    def __init__(self, dataframe: pd.DataFrame, target: str, database: Database,
                 service: DatasetService, task_id: int, version_id: int,
                 project_root: str | Path, parent=None):
        super().__init__(parent)
        self.df = dataframe.copy(deep=True)
        self.target = target
        self.database = database
        self.service = service
        self.task_id = task_id
        self.version_id = version_id
        self.project_root = Path(project_root)
        self.result: RegressionResult | None = None
        self._build_ui()
        self._populate_features()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)
        intro = QLabel("Выберите факторы и нажмите «Обучить модель». Программа сама выполнит разбиение 70/15/15 и заполнит пропуски медианой, рассчитанной только на обучающей выборке.")
        intro.setWordWrap(True)
        intro.setObjectName("Muted")
        root.addWidget(intro)
        card = QFrame(); card.setObjectName("Card")
        layout = QVBoxLayout(card)
        heading = QLabel("Факторы модели"); heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.feature_table = QTableWidget(0, 4)
        self.feature_table.setHorizontalHeaderLabels(["Включить", "Фактор", "Тип", "Пропуски"])
        self.feature_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.feature_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.feature_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.feature_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.feature_table.setAlternatingRowColors(True)
        self.feature_table.setMinimumHeight(260)
        layout.addWidget(self.feature_table)
        controls = QHBoxLayout()
        self.train_spin = QSpinBox(); self.train_spin.setRange(50, 90); self.train_spin.setValue(70); self.train_spin.setSuffix(" %")
        self.validation_spin = QSpinBox(); self.validation_spin.setRange(5, 30); self.validation_spin.setValue(15); self.validation_spin.setSuffix(" %")
        self.test_spin = QSpinBox(); self.test_spin.setRange(5, 30); self.test_spin.setValue(15); self.test_spin.setSuffix(" %")
        self.seed_spin = QSpinBox(); self.seed_spin.setRange(0, 999999); self.seed_spin.setValue(42)
        form = QFormLayout()
        form.addRow("Обучающая выборка:", self.train_spin)
        form.addRow("Валидационная:", self.validation_spin)
        form.addRow("Тестовая:", self.test_spin)
        form.addRow("Начальное число:", self.seed_spin)
        controls.addLayout(form)
        controls.addStretch(1)
        self.train_button = QPushButton("Обучить модель")
        self.train_button.setObjectName("PrimaryButton")
        self.train_button.clicked.connect(self._train)
        controls.addWidget(self.train_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(controls)
        self.status = QLabel("Модель ещё не обучена.")
        self.status.setWordWrap(True)
        self.status.setObjectName("Muted")
        layout.addWidget(self.status)
        root.addWidget(card, 1)

    def _populate_features(self):
        numeric = [c for c in self.df.columns if c != self.target and pd.api.types.is_numeric_dtype(self.df[c])]
        selected = set(self.service.load_factor_selection(self.task_id, self.version_id))
        if not selected:
            # Convenient default: include all numeric columns; user can uncheck unnecessary ones.
            selected = set(numeric)
        self.feature_table.setRowCount(len(numeric))
        for row, name in enumerate(numeric):
            check = QTableWidgetItem("")
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
            self.feature_table.setItem(row, 0, check)
            self.feature_table.setItem(row, 1, QTableWidgetItem(str(name)))
            self.feature_table.setItem(row, 2, QTableWidgetItem(str(self.df[name].dtype)))
            self.feature_table.setItem(row, 3, QTableWidgetItem(str(int(self.df[name].isna().sum()))))
        if not numeric:
            self.status.setText("Не найдены числовые факторы. Вернитесь в ИАД и выполните кодирование категориальных признаков.")

    def selected_features(self) -> list[str]:
        return [self.feature_table.item(r, 1).text() for r in range(self.feature_table.rowCount())
                if self.feature_table.item(r, 0).checkState() == Qt.CheckState.Checked]

    def _train(self):
        features = self.selected_features()
        if not features:
            QMessageBox.warning(self, "Обучение модели", "Отметьте хотя бы один фактор.")
            return
        train, val, test = self.train_spin.value(), self.validation_spin.value(), self.test_spin.value()
        if train + val + test != 100:
            QMessageBox.warning(self, "Разбиение данных", "Сумма долей обучающей, валидационной и тестовой выборок должна составлять 100%.")
            return
        self.train_button.setEnabled(False)
        self.status.setText("Выполняется разбиение данных, обучение и сохранение результатов…")
        self.worker = ModelWorker(self.df, self.target, features, train, val, test,
            self.seed_spin.value(), self.project_root, self.database, self.task_id, self.version_id)
        self.worker.completed.connect(self._training_completed)
        self.worker.failed.connect(self._training_failed)
        self.worker.start()

    def _training_completed(self, result, model_id: int):
        self.result = result
        self.status.setText(
            f"Модель обучена. Объектов: обучающая — {result.n_train:,}; "
            f"валидационная — {result.n_validation:,}; тестовая — {result.n_test:,}. "
            f"Тестовый R² = {result.metrics['Тестовая']['R²']:.4f}.\n"
            f"Файл модели: {result.model_path}\nЗапись в базе данных: модель № {model_id}."
        )
        self.train_button.setEnabled(True)
        self.model_trained.emit(result)
        QMessageBox.information(self, "Обучение завершено", "Модель успешно обучена. Перейдите на вкладку «Оценка».")

    def _training_failed(self, message: str):
        self.train_button.setEnabled(True)
        self.status.setText("Не удалось обучить модель.")
        QMessageBox.critical(self, "Ошибка обучения", message)

    def apply_factor_selection(self, selected: list[str]):
        selected_set = set(selected)
        for row in range(self.feature_table.rowCount()):
            item = self.feature_table.item(row, 0)
            name = self.feature_table.item(row, 1).text()
            item.setCheckState(Qt.CheckState.Checked if name in selected_set else Qt.CheckState.Unchecked)
        self.status.setText(f"Получен сохранённый выбор факторов: {len(selected_set)}. Проверьте состав и обучите модель.")

    def set_context(self, dataframe: pd.DataFrame, version_id: int):
        self.df = dataframe.copy(deep=True)
        self.version_id = int(version_id)
        self.result = None
        self._populate_features()
        self.status.setText("Версия данных изменилась. Обучите модель заново.")
