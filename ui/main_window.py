from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFrame,
    QLabel, QPushButton, QFileDialog, QLineEdit, QTextEdit, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QProgressDialog,
    QFormLayout, QSizePolicy, QSplitter, QAbstractItemView
)

from database.db import Database
from services.dataset_service import DatasetService, DatasetImportResult
from services.workers import ImportWorker
from ui.regression_window import RegressionWindow


class MetricCard(QFrame):
    def __init__(self, caption: str, value: str = "—"):
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 10, 13, 10)
        self.value_label = QLabel(value)
        self.value_label.setObjectName("MetricValue")
        caption_label = QLabel(caption)
        caption_label.setObjectName("MetricCaption")
        layout.addWidget(self.value_label)
        layout.addWidget(caption_label)

    def set_value(self, value: str):
        self.value_label.setText(value)


class MainWindow(QMainWindow):
    def __init__(self, database: Database, service: DatasetService, project_root: Path):
        super().__init__()
        self.database = database
        self.service = service
        self.project_root = project_root
        self.import_result: DatasetImportResult | None = None
        self.feature_ids: dict[str, int] = {}
        self.worker: ImportWorker | None = None
        self.regression_window: RegressionWindow | None = None
        self.progress: QProgressDialog | None = None

        self.setWindowTitle("Анализ данных и решение задач регрессии")
        self.resize(1320, 850)
        self.setMinimumSize(1080, 700)
        self._build_ui()
        self.statusBar().showMessage("Загрузите датасет, чтобы начать работу.")

    def _card(self, title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        if title:
            label = QLabel(title)
            label.setObjectName("SectionTitle")
            layout.addWidget(label)
        return frame, layout

    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        heading = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Анализ данных и решение задач регрессии")
        title.setObjectName("Title")
        subtitle = QLabel("Исследовательский анализ данных · Подготовка · Множественная линейная регрессия")
        subtitle.setObjectName("Muted")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        heading.addLayout(title_box)
        heading.addStretch(1)
        self.load_button = QPushButton("Загрузить датасет")
        self.load_button.setObjectName("PrimaryButton")
        self.load_button.clicked.connect(self.choose_file)
        heading.addWidget(self.load_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(heading)

        top = QHBoxLayout()
        top.setSpacing(14)

        dataset_card, dataset_layout = self._card("Датасет")
        self.file_label = QLabel("Файл не загружен")
        self.file_label.setObjectName("Muted")
        self.file_label.setWordWrap(True)
        dataset_layout.addWidget(self.file_label)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Например, бронирование отелей")
        self.description_edit = QTextEdit()
        self.description_edit.setPlaceholderText("Краткое описание содержимого датасета")
        self.description_edit.setFixedHeight(64)
        self.topic_edit = QLineEdit()
        self.topic_edit.setPlaceholderText("Например, прогноз средней стоимости проживания")
        form.addRow("Название:", self.name_edit)
        form.addRow("Описание:", self.description_edit)
        form.addRow("Тема работы:", self.topic_edit)
        dataset_layout.addLayout(form)
        self.save_metadata_button = QPushButton("Сохранить описание")
        self.save_metadata_button.setEnabled(False)
        self.save_metadata_button.clicked.connect(self.save_metadata)
        dataset_layout.addWidget(self.save_metadata_button, alignment=Qt.AlignmentFlag.AlignRight)
        top.addWidget(dataset_card, 3)

        target_card, target_layout = self._card("Задача регрессии")
        hint = QLabel("Выберите числовой признак, значение которого требуется прогнозировать.")
        hint.setWordWrap(True)
        hint.setObjectName("Muted")
        target_layout.addWidget(hint)
        target_layout.addWidget(QLabel("Целевой признак"))
        self.target_combo = QComboBox()
        self.target_combo.addItem("Сначала загрузите датасет", None)
        self.target_combo.setEnabled(False)
        self.target_combo.currentIndexChanged.connect(self._target_changed)
        target_layout.addWidget(self.target_combo)
        self.target_warning = QLabel("")
        self.target_warning.setWordWrap(True)
        self.target_warning.setStyleSheet("color: #A45B12;")
        target_layout.addWidget(self.target_warning)
        target_layout.addStretch(1)
        top.addWidget(target_card, 2)
        root.addLayout(top)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(10)
        self.metrics = [
            MetricCard("Строк"), MetricCard("Признаков"), MetricCard("Числовых"),
            MetricCard("Категориальных"), MetricCard("Пропусков"), MetricCard("Дубликатов")
        ]
        for i, card in enumerate(self.metrics):
            metrics_grid.addWidget(card, 0, i)
        root.addLayout(metrics_grid)

        tables = QSplitter(Qt.Orientation.Horizontal)
        tables.setChildrenCollapsible(False)
        tables.setHandleWidth(8)
        feature_card, feature_layout = self._card("Структура признаков")
        feature_card.setMinimumWidth(250)
        self.feature_table = QTableWidget(0, 4)
        self.feature_table.setHorizontalHeaderLabels(["№", "Признак", "Тип", "Пропуски"])
        self._configure_table(self.feature_table)
        self.feature_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        feature_layout.addWidget(self.feature_table)
        tables.addWidget(feature_card)

        preview_card, preview_layout = self._card("Предпросмотр данных")
        preview_card.setMinimumWidth(560)
        self.preview_label = QLabel("После загрузки здесь появятся первые строки датасета.")
        self.preview_label.setObjectName("Muted")
        preview_layout.addWidget(self.preview_label)
        self.preview_table = QTableWidget(0, 0)
        self._configure_table(self.preview_table)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.preview_table.horizontalHeader().setMinimumSectionSize(90)
        self.preview_table.horizontalHeader().setDefaultSectionSize(125)
        self.preview_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        preview_layout.addWidget(self.preview_table)
        tables.addWidget(preview_card)
        tables.setStretchFactor(0, 1)
        tables.setStretchFactor(1, 3)
        tables.setSizes([300, 900])
        root.addWidget(tables, 1)

        footer = QHBoxLayout()
        footer.addWidget(QLabel("Переход к вариантам лабораторной работы"))
        footer.addStretch(1)
        self.my_variant_button = QPushButton("Мой вариант")
        self.my_variant_button.setObjectName("PrimaryButton")
        self.my_variant_button.setEnabled(False)
        self.my_variant_button.clicked.connect(self.open_my_variant)
        self.second_variant_button = QPushButton("Вариант второго участника")
        self.second_variant_button.setEnabled(False)
        self.second_variant_button.setToolTip("Форма второго участника пока не реализована.")
        footer.addWidget(self.my_variant_button)
        footer.addWidget(self.second_variant_button)
        root.addLayout(footer)

        self.setCentralWidget(central)

    @staticmethod
    def _configure_table(table: QTableWidget):
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите датасет", "", "Табличные файлы (*.csv *.xlsx)"
        )
        if not path:
            return
        self.load_button.setEnabled(False)
        self.my_variant_button.setEnabled(False)
        self.progress = QProgressDialog("Подготовка импорта…", None, 0, 0, self)
        self.progress.setWindowTitle("Загрузка датасета")
        self.progress.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress.setMinimumDuration(0)
        self.progress.show()
        self.worker = ImportWorker(self.service, path)
        self.worker.status.connect(self._set_import_status)
        self.worker.succeeded.connect(self._import_succeeded)
        self.worker.failed.connect(self._import_failed)
        self.worker.finished.connect(self._import_finished)
        self.worker.start()

    def _set_import_status(self, message: str):
        if self.progress:
            self.progress.setLabelText(message)

    def _import_succeeded(self, result: DatasetImportResult):
        self.import_result = result
        self.name_edit.setText(Path(result.original_filename).stem)
        self.description_edit.clear()
        self.topic_edit.clear()
        self.file_label.setText(f"{result.original_filename}  ·  {result.row_count:,} строк  ·  {result.column_count} столбцов".replace(",", " "))
        self.save_metadata_button.setEnabled(True)
        self._fill_metrics(result)
        self._fill_feature_table(result)
        self._fill_preview(result.dataframe)
        self._fill_target_combo(result)
        self.my_variant_button.setEnabled(self.target_combo.count() > 1)
        self.statusBar().showMessage(f"Датасет загружен и сохранён в базе данных. Версия №{result.version_id}.")

    def _import_failed(self, message: str):
        QMessageBox.critical(self, "Ошибка загрузки", message)
        self.statusBar().showMessage("Не удалось загрузить датасет.")

    def _import_finished(self):
        if self.progress:
            self.progress.close()
            self.progress = None
        self.load_button.setEnabled(True)
        self.worker = None

    def _fill_metrics(self, result: DatasetImportResult):
        values = [result.row_count, result.column_count, result.numeric_count,
                  result.categorical_count, result.missing_count, result.duplicate_count]
        for card, value in zip(self.metrics, values):
            card.set_value(f"{value:,}".replace(",", " "))

    def _fill_feature_table(self, result: DatasetImportResult):
        self.feature_table.setRowCount(0)
        stats_by_position = {s["position"]: s for s in result.stats_rows}
        rows = self.database.fetchall(
            "SELECT feature_id, position, source_column, data_type, semantic_type FROM Feature WHERE dataset_id=? ORDER BY position",
            (result.dataset_id,),
        )
        self.feature_ids.clear()
        for row_data in rows:
            position = int(row_data["position"])
            stats = stats_by_position[position]
            row = self.feature_table.rowCount()
            self.feature_table.insertRow(row)
            values = [str(position), row_data["source_column"], row_data["semantic_type"], str(stats["missing_count"])]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (0, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.feature_table.setItem(row, col, item)
            self.feature_ids[row_data["source_column"]] = int(row_data["feature_id"])

    def _fill_preview(self, dataframe: pd.DataFrame):
        columns = list(dataframe.columns)
        self.preview_table.clear()
        self.preview_table.setColumnCount(len(columns))
        self.preview_table.setHorizontalHeaderLabels([str(column) for column in columns])
        preview = dataframe.loc[:, columns].head(12)
        self.preview_table.setRowCount(len(preview))
        for row_index, (_, series) in enumerate(preview.iterrows()):
            for column_index, value in enumerate(series.tolist()):
                if pd.isna(value):
                    text = "—"
                else:
                    text = str(value)
                    if len(text) > 60:
                        text = text[:57] + "…"
                self.preview_table.setItem(row_index, column_index, QTableWidgetItem(text))
        self.preview_label.setText(
            f"Первые {len(preview)} строк · показаны все {len(columns)} столбцов. "
            "Для просмотра крайних столбцов используйте горизонтальную прокрутку."
        )

    def _fill_target_combo(self, result: DatasetImportResult):
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self.target_combo.addItem("Выберите целевой признак…", None)
        rows = self.database.fetchall(
            "SELECT feature_id, source_column, semantic_type FROM Feature WHERE dataset_id=? ORDER BY position",
            (result.dataset_id,),
        )
        for row in rows:
            series = result.dataframe[row["source_column"]]
            if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
                label = str(row["source_column"])
                if row["semantic_type"] == "Бинарный числовой":
                    label += "  (бинарный — лучше классификация)"
                self.target_combo.addItem(label, int(row["feature_id"]))
        self.target_combo.setEnabled(self.target_combo.count() > 1)
        self.target_combo.blockSignals(False)
        self._target_changed()

    def _target_changed(self):
        if not self.import_result or self.target_combo.currentData() is None:
            self.target_warning.setText("")
            self.my_variant_button.setEnabled(False)
            return
        target_name = self.target_combo.currentText().split("  (")[0]
        feature = next((f for f in self.import_result.feature_rows if f["source_column"] == target_name), None)
        is_binary = feature is not None and feature["semantic_type"] == "Бинарный числовой"
        self.target_warning.setText(
            "Внимание: выбран бинарный признак. Для него обычно применяют классификацию. Продолжить можно, но проверьте постановку задачи."
            if is_binary else "Целевой признак выбран. Его можно изменить до открытия формы."
        )
        self.my_variant_button.setEnabled(True)

    def save_metadata(self):
        if not self.import_result:
            return
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "Не заполнено название", "Введите название датасета.")
            return
        self.service.update_metadata(
            self.import_result.dataset_id, self.name_edit.text(),
            self.description_edit.toPlainText(), self.topic_edit.text()
        )
        self.statusBar().showMessage("Описание датасета сохранено.")

    def open_my_variant(self):
        if not self.import_result:
            return
        feature_id = self.target_combo.currentData()
        if feature_id is None:
            QMessageBox.warning(self, "Не выбрана цель", "Сначала выберите целевой признак.")
            return
        self.save_metadata()
        target_name = self.target_combo.currentText().split("  (")[0]
        feature = next((f for f in self.import_result.feature_rows if f["source_column"] == target_name), None)
        if feature and feature["semantic_type"] == "Бинарный числовой":
            answer = QMessageBox.question(
                self, "Проверка постановки задачи",
                "Выбран бинарный целевой признак. Он обычно подходит для классификации, а не регрессии. Всё равно открыть задачу регрессии?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        task_id = self.service.create_or_get_task(
            self.import_result.dataset_id, int(feature_id),
            self.name_edit.text().strip(), target_name
        )
        self.regression_window = RegressionWindow(
            dataframe=self.import_result.dataframe,
            dataset_name=self.name_edit.text().strip(),
            target=target_name,
            task_id=task_id,
            version_id=self.import_result.version_id,
            feature_ids=self.feature_ids,
            database=self.database,
            service=self.service,
            project_root=self.project_root,
            version_name="Исходная версия",
            parent=self,
        )
        self.regression_window.show()
        self.regression_window.raise_()
        self.regression_window.activateWindow()
