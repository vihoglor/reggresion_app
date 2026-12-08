from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import seaborn as sns
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QTabWidget,
    QTableView, QHeaderView, QPushButton, QComboBox,
    QLineEdit, QDoubleSpinBox, QMessageBox, QProgressDialog, QFormLayout,
    QSizePolicy, QAbstractItemView, QScrollArea, QListWidget, QListWidgetItem, QCheckBox, QSpinBox,
)

from database.db import Database
from services.data_analysis import (
    available_missing_methods,
    correlation_matrix,
    correlation_strength,
    correlation_recommendations,
    duplicate_rows,
    is_numeric_feature,
    missing_values_summary,
    preview_missing_operation,
    remove_duplicate_rows,
)
from services.dataset_service import DatasetService, ProcessedVersionResult
from services.preprocessing import (
    add_one_hot_columns,
    add_ordinal_column,
    add_binary_columns,
    convert_feature_type,
    preview_scaling,
)
from services.workers import VersionSaveWorker


class EdaTab(QWidget):
    """Инструменты ИАД с предварительным просмотром и подтверждением операций."""

    version_changed = Signal(object, int, str)

    def __init__(
        self,
        dataframe: pd.DataFrame,
        target: str,
        database: Database,
        service: DatasetService,
        task_id: int,
        version_id: int,
        version_name: str,
        feature_ids: dict[str, int],
        project_root: str | Path,
        parent=None,
    ):
        super().__init__(parent)
        self.df = dataframe.copy(deep=True)
        self.target = target
        self.database = database
        self.service = service
        self.task_id = task_id
        self.version_id = version_id
        self.version_name = version_name
        self.feature_ids = dict(feature_ids)
        self.project_root = Path(project_root)
        self.operation_worker: VersionSaveWorker | None = None
        self.progress: QProgressDialog | None = None
        self._pending_result: pd.DataFrame | None = None
        self._pending_parameters: dict[str, Any] | None = None
        self._pending_operation_type = ""
        self._pending_feature_id: int | None = None
        self._pending_method = ""
        self._pending_result_text = ""
        self._encoding_pending_result: pd.DataFrame | None = None
        self._encoding_pending_parameters: dict[str, Any] | None = None
        self._encoding_pending_method = ""
        self._type_pending_result: pd.DataFrame | None = None
        self._type_pending_parameters: dict[str, Any] | None = None

        self._build_ui()
        self._refresh_all()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self.version_label = QLabel()
        self.version_label.setObjectName("Muted")
        root.addWidget(self.version_label)

        self.sections = QTabWidget()
        self.sections.addTab(self._build_overview_tab(), "Обзор")
        self.sections.addTab(self._build_missing_tab(), "Пропуски")
        self.sections.addTab(self._build_duplicates_tab(), "Дубликаты")
        self.sections.addTab(self._build_visualization_tab(), "Визуализация")
        self.sections.addTab(self._build_correlations_tab(), "Зависимости")
        self.sections.addTab(self._build_preparation_tab(), "Подготовка")
        self.sections.addTab(self._build_history_tab(), "История версий")
        root.addWidget(self.sections, 1)

    @staticmethod
    def _card(title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(9)
        if title:
            label = QLabel(title)
            label.setObjectName("SectionTitle")
            layout.addWidget(label)
        return frame, layout

    @staticmethod
    def _configure_table(view: QTableView):
        view.setAlternatingRowColors(True)
        view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        view.verticalHeader().setVisible(False)
        view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @staticmethod
    def _set_table(view: QTableView, headers: list[str], rows: list[list[Any]]):
        model = QStandardItemModel(view)
        model.setHorizontalHeaderLabels(headers)
        for row in rows:
            items = []
            for value in row:
                item = QStandardItem("—" if value is None else str(value))
                item.setEditable(False)
                items.append(item)
            model.appendRow(items)
        view.setModel(model)
        view.resizeColumnsToContents()

    @staticmethod
    def _format(value: Any) -> str:
        try:
            if pd.isna(value):
                return "—"
            return f"{float(value):.5g}"
        except (TypeError, ValueError):
            return "—"

    def _build_overview_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        summary_card, summary_layout = self._card("Общая характеристика текущей версии")
        self.overview_summary = QLabel()
        self.overview_summary.setWordWrap(True)
        summary_layout.addWidget(self.overview_summary)
        layout.addWidget(summary_card)

        stats_card, stats_layout = self._card("Статистические характеристики признаков")
        self.overview_table = QTableView()
        self._configure_table(self.overview_table)
        self.overview_table.setMinimumHeight(220)
        stats_layout.addWidget(self.overview_table)
        layout.addWidget(stats_card, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        return scroll

    def _build_missing_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        config_card, config_layout = self._card("Настройка обработки пропусков")
        form = QFormLayout()
        self.missing_columns = QTableView()
        self._configure_table(self.missing_columns)
        self.missing_columns.setMinimumHeight(130)
        self.missing_columns.setMaximumHeight(190)
        form.addRow("Признаки с пропусками:", self.missing_columns)
        self.missing_method = QComboBox()
        self.missing_method.currentTextChanged.connect(self._missing_method_changed)
        form.addRow("Метод обработки:", self.missing_method)
        self.missing_value_label = QLabel("Значение:")
        self.missing_value = QLineEdit()
        self.missing_value.setPlaceholderText("Введите число или категорию")
        self.missing_value.textChanged.connect(lambda _text: self.missing_apply_button.setEnabled(False))
        form.addRow(self.missing_value_label, self.missing_value)
        config_layout.addLayout(form)
        buttons = QHBoxLayout()
        self.missing_preview_button = QPushButton("Показать предварительный результат")
        self.missing_preview_button.clicked.connect(self._preview_missing)
        self.missing_apply_button = QPushButton("Подтвердить и создать версию")
        self.missing_apply_button.setObjectName("PrimaryButton")
        self.missing_apply_button.setEnabled(False)
        self.missing_apply_button.clicked.connect(self._apply_missing)
        buttons.addWidget(self.missing_preview_button)
        buttons.addWidget(self.missing_apply_button)
        config_layout.addLayout(buttons)
        self.missing_result_label = QLabel("Выберите признаки и метод, чтобы увидеть предварительный результат.")
        self.missing_result_label.setWordWrap(True)
        self.missing_result_label.setObjectName("Muted")
        config_layout.addWidget(self.missing_result_label)
        layout.addWidget(config_card)

        preview_card, preview_layout = self._card("Предварительный просмотр результата (первые 100 строк)")
        self.missing_preview_table = QTableView()
        self._configure_table(self.missing_preview_table)
        preview_layout.addWidget(self.missing_preview_table)
        layout.addWidget(preview_card, 1)
        return page

    def _build_duplicates_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        card, card_layout = self._card("Поиск полных дубликатов")
        self.duplicates_summary = QLabel()
        self.duplicates_summary.setWordWrap(True)
        card_layout.addWidget(self.duplicates_summary)
        buttons = QHBoxLayout()
        self.duplicates_preview_button = QPushButton("Показать повторяющиеся строки")
        self.duplicates_preview_button.clicked.connect(self._show_duplicates)
        self.duplicates_remove_button = QPushButton("Удалить дубликаты и создать версию")
        self.duplicates_remove_button.setObjectName("PrimaryButton")
        self.duplicates_remove_button.clicked.connect(self._remove_duplicates)
        buttons.addWidget(self.duplicates_preview_button)
        buttons.addWidget(self.duplicates_remove_button)
        card_layout.addLayout(buttons)
        layout.addWidget(card)
        table_card, table_layout = self._card("Найденные повторные строки (не более 200)")
        self.duplicates_table = QTableView()
        self._configure_table(self.duplicates_table)
        table_layout.addWidget(self.duplicates_table)
        layout.addWidget(table_card, 1)
        return page

    def _build_visualization_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        controls_card, controls_layout = self._card("Параметры графика")
        form = QFormLayout()
        self.plot_feature = QComboBox()
        self.plot_feature.currentTextChanged.connect(self._plot_feature_changed)
        form.addRow("Признак:", self.plot_feature)
        self.plot_type = QComboBox()
        self.plot_type.currentTextChanged.connect(self._plot_type_changed)
        form.addRow("Тип графика:", self.plot_type)
        self.plot_target = QComboBox()
        form.addRow("Целевой признак для зависимости:", self.plot_target)
        controls_layout.addLayout(form)
        self.plot_button = QPushButton("Построить график")
        self.plot_button.setObjectName("PrimaryButton")
        self.plot_button.clicked.connect(self._draw_plot)
        controls_layout.addWidget(self.plot_button, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(controls_card)

        plot_card, plot_layout = self._card("Визуализация")
        plot_card.setMinimumHeight(0)
        plot_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        plot_layout.setContentsMargins(10, 8, 10, 8)
        plot_layout.setSpacing(0)
        self.figure = Figure(figsize=(7, 4.0), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(0, 0)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        plot_layout.addWidget(self.canvas, 1)
        layout.addWidget(plot_card, 1)
        page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        return page

    def _build_preparation_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.preparation_sections = QTabWidget()
        self.preparation_sections.addTab(self._build_encoding_page(), "Кодирование")
        self.preparation_sections.addTab(self._build_scaling_page(), "Масштабирование")
        self.preparation_sections.addTab(self._build_type_conversion_page(), "Типы данных")
        layout.addWidget(self.preparation_sections, 1)
        return page

    def _build_encoding_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        card, card_layout = self._card("Кодирование категориальных признаков")
        form = QFormLayout()
        self.encoding_feature = QComboBox()
        form.addRow("Категориальный признак:", self.encoding_feature)
        self.encoding_method = QComboBox()
        self.encoding_method.addItem("One-Hot Encoding", "onehot")
        self.encoding_method.addItem("Ordinal Encoding", "ordinal")
        self.encoding_method.addItem("Binary Encoding", "binary")
        self.encoding_method.addItem("Target Encoding", "target")
        form.addRow("Метод:", self.encoding_method)
        self.encoding_order = QLineEdit()
        self.encoding_order.setPlaceholderText("Например: низкий | средний | высокий")
        self.encoding_order_label = QLabel("Порядок категорий:")
        form.addRow(self.encoding_order_label, self.encoding_order)
        self.encoding_drop_first = QCheckBox("Исключить первую категорию (уменьшает мультиколлинеарность)")
        self.encoding_drop_first.setChecked(True)
        self.encoding_drop_first_label = QLabel("Параметр One-Hot:")
        form.addRow(self.encoding_drop_first_label, self.encoding_drop_first)
        self.encoding_drop_source = QCheckBox("Удалить исходный фактор из новой версии после кодирования")
        self.encoding_drop_source.setChecked(True)
        form.addRow("Исходный фактор:", self.encoding_drop_source)
        self.encoding_target_smoothing = QDoubleSpinBox()
        self.encoding_target_smoothing.setRange(0.1, 1000.0)
        self.encoding_target_smoothing.setDecimals(1)
        self.encoding_target_smoothing.setValue(10.0)
        self.encoding_target_smoothing_label = QLabel("Сглаживание Target Encoding:")
        form.addRow(self.encoding_target_smoothing_label, self.encoding_target_smoothing)
        self.encoding_target_min_samples = QSpinBox()
        self.encoding_target_min_samples.setRange(1, 100000)
        self.encoding_target_min_samples.setValue(20)
        self.encoding_target_min_samples_label = QLabel("Минимум объектов в категории:")
        form.addRow(self.encoding_target_min_samples_label, self.encoding_target_min_samples)
        self.encoding_target_folds = QSpinBox()
        self.encoding_target_folds.setRange(2, 20)
        self.encoding_target_folds.setValue(5)
        self.encoding_target_folds_label = QLabel("Число OOF-фолдов:")
        form.addRow(self.encoding_target_folds_label, self.encoding_target_folds)
        card_layout.addLayout(form)
        buttons = QHBoxLayout()
        self.encoding_preview_button = QPushButton("Предпросмотр кодирования")
        self.encoding_preview_button.clicked.connect(self._preview_encoding)
        self.encoding_apply_button = QPushButton("Подтвердить кодирование")
        self.encoding_apply_button.setObjectName("PrimaryButton")
        self.encoding_apply_button.setEnabled(False)
        self.encoding_apply_button.clicked.connect(self._apply_encoding)
        buttons.addWidget(self.encoding_preview_button)
        buttons.addWidget(self.encoding_apply_button)
        card_layout.addLayout(buttons)
        self.encoding_summary = QLabel(
            "Выберите метод. По умолчанию исходный фактор заменяется закодированными признаками; предыдущие версии сохраняют исходные данные."
        )
        self.encoding_summary.setWordWrap(True)
        self.encoding_summary.setObjectName("Muted")
        card_layout.addWidget(self.encoding_summary)
        layout.addWidget(card)

        preview_card, preview_layout = self._card("Предварительный результат кодирования (первые 100 строк)")
        self.encoding_preview_table = QTableView()
        self._configure_table(self.encoding_preview_table)
        preview_layout.addWidget(self.encoding_preview_table)
        layout.addWidget(preview_card, 1)

        plans_card, plans_layout = self._card("Сохранённые планы кодирования")
        self.encoding_plans_table = QTableView()
        self._configure_table(self.encoding_plans_table)
        self.encoding_plans_table.setMinimumHeight(90)
        plans_layout.addWidget(self.encoding_plans_table)
        layout.addWidget(plans_card)

        self.encoding_feature.currentTextChanged.connect(self._update_encoding_category_hint)
        self.encoding_feature.currentTextChanged.connect(self._invalidate_encoding_preview)
        self.encoding_method.currentTextChanged.connect(self._encoding_method_changed)
        self.encoding_order.textChanged.connect(self._invalidate_encoding_preview)
        self.encoding_drop_first.stateChanged.connect(self._invalidate_encoding_preview)
        self.encoding_drop_source.stateChanged.connect(self._invalidate_encoding_preview)
        self.encoding_target_smoothing.valueChanged.connect(self._invalidate_encoding_preview)
        self.encoding_target_min_samples.valueChanged.connect(self._invalidate_encoding_preview)
        self.encoding_target_folds.valueChanged.connect(self._invalidate_encoding_preview)
        self._encoding_method_changed(self.encoding_method.currentText())
        return page

    def _build_scaling_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        card, card_layout = self._card("Настройка масштабирования числовых факторов")
        form = QFormLayout()
        self.scaling_method = QComboBox()
        self.scaling_method.addItems(["StandardScaler", "RobustScaler", "MinMaxScaler"])
        form.addRow("Метод:", self.scaling_method)
        self.scaling_features = QListWidget()
        self.scaling_features.setMaximumHeight(150)
        form.addRow("Числовые факторы:", self.scaling_features)
        card_layout.addLayout(form)
        buttons = QHBoxLayout()
        self.scaling_preview_button = QPushButton("Предпросмотр на первых 100 строках")
        self.scaling_preview_button.clicked.connect(self._preview_scaling)
        self.scaling_save_button = QPushButton("Сохранить настройки для модели")
        self.scaling_save_button.setObjectName("PrimaryButton")
        self.scaling_save_button.setEnabled(False)
        self.scaling_save_button.clicked.connect(self._save_scaling_plan)
        buttons.addWidget(self.scaling_preview_button)
        buttons.addWidget(self.scaling_save_button)
        card_layout.addLayout(buttons)
        self.scaling_summary = QLabel(
            "Важно: предпросмотр носит ознакомительный характер. Для предотвращения утечки данных "
            "фактический scaler будет обучен только на обучающей выборке после разбиения данных. "
            "Целевая переменная исключена из списка."
        )
        self.scaling_summary.setWordWrap(True)
        self.scaling_summary.setObjectName("Muted")
        card_layout.addWidget(self.scaling_summary)
        layout.addWidget(card)

        preview_card, preview_layout = self._card("Предварительно преобразованные значения")
        self.scaling_preview_table = QTableView()
        self._configure_table(self.scaling_preview_table)
        preview_layout.addWidget(self.scaling_preview_table)
        layout.addWidget(preview_card, 1)

        plans_card, plans_layout = self._card("Сохранённые планы масштабирования")
        self.scaling_plans_table = QTableView()
        self._configure_table(self.scaling_plans_table)
        self.scaling_plans_table.setMinimumHeight(110)
        plans_layout.addWidget(self.scaling_plans_table)
        layout.addWidget(plans_card)

        self.scaling_method.currentTextChanged.connect(self._invalidate_scaling_preview)
        self.scaling_features.itemChanged.connect(self._invalidate_scaling_preview)
        return page

    def _build_type_conversion_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        card, card_layout = self._card("Преобразование типа данных")
        form = QFormLayout()
        self.type_source = QComboBox()
        form.addRow("Исходный признак:", self.type_source)
        self.type_target = QComboBox()
        self.type_target.addItems(["Числовой", "Категориальный", "Логический", "Дата и время"])
        form.addRow("Новый тип:", self.type_target)
        self.type_output_name = QLineEdit()
        self.type_output_name.setPlaceholderText("Название нового столбца")
        form.addRow("Название результата:", self.type_output_name)
        card_layout.addLayout(form)
        buttons = QHBoxLayout()
        self.type_preview_button = QPushButton("Предпросмотр преобразования")
        self.type_preview_button.clicked.connect(self._preview_type_conversion)
        self.type_apply_button = QPushButton("Подтвердить и создать версию")
        self.type_apply_button.setObjectName("PrimaryButton")
        self.type_apply_button.setEnabled(False)
        self.type_apply_button.clicked.connect(self._apply_type_conversion)
        buttons.addWidget(self.type_preview_button)
        buttons.addWidget(self.type_apply_button)
        card_layout.addLayout(buttons)
        self.type_summary = QLabel(
            "Создаётся отдельный столбец с новым типом. Исходный признак остаётся без изменений."
        )
        self.type_summary.setWordWrap(True)
        self.type_summary.setObjectName("Muted")
        card_layout.addWidget(self.type_summary)
        layout.addWidget(card)

        preview_card, preview_layout = self._card("Предварительный результат преобразования (первые 100 строк)")
        self.type_preview_table = QTableView()
        self._configure_table(self.type_preview_table)
        preview_layout.addWidget(self.type_preview_table)
        layout.addWidget(preview_card, 1)

        self.type_source.currentTextChanged.connect(self._type_source_changed)
        self.type_target.currentTextChanged.connect(self._type_target_changed)
        self.type_output_name.textChanged.connect(self._invalidate_type_preview)
        self._type_target_changed(self.type_target.currentText())
        return page

    def _update_encoding_category_hint(self, column: str):
        if not column or column not in self.df.columns:
            return
        categories = [str(value) for value in pd.unique(self.df[column].dropna())]
        preview = ", ".join(categories[:15])
        if len(categories) > 15:
            preview += f", ... (+{len(categories) - 15})"
        self.encoding_summary.setText(
            f"Категорий в признаке: {len(categories)}. Примеры: {preview or 'нет'}. "
            "Исходный столбец будет удалён из новой версии, если установлен соответствующий флажок."
        )

    def _encoding_method_changed(self, _method: str):
        method = self.encoding_method.currentData()
        self.encoding_order.setVisible(method == "ordinal")
        self.encoding_order_label.setVisible(method == "ordinal")
        self.encoding_drop_first.setVisible(method == "onehot")
        self.encoding_drop_first_label.setVisible(method == "onehot")
        target_widgets = (
            (self.encoding_target_smoothing, self.encoding_target_smoothing_label),
            (self.encoding_target_min_samples, self.encoding_target_min_samples_label),
            (self.encoding_target_folds, self.encoding_target_folds_label),
        )
        for widget, label in target_widgets:
            widget.setVisible(method == "target")
            label.setVisible(method == "target")
        self.encoding_apply_button.setText(
            "Сохранить план для модели" if method == "target" else "Подтвердить и создать версию"
        )
        self._invalidate_encoding_preview()

    def _invalidate_encoding_preview(self, *_):
        self._encoding_pending_result = None
        self._encoding_pending_parameters = None
        self._encoding_pending_method = ""
        if hasattr(self, "encoding_apply_button"):
            self.encoding_apply_button.setEnabled(False)

    def _preview_encoding(self):
        column = self.encoding_feature.currentText()
        method_code = self.encoding_method.currentData()
        if not column:
            return
        drop_source = self.encoding_drop_source.isChecked()
        try:
            if method_code == "onehot":
                result = add_one_hot_columns(
                    self.df, column, self.encoding_drop_first.isChecked(),
                    max_features=100, drop_source=drop_source,
                )
                method = "One-Hot Encoding"
                parameters = {
                    "feature": column,
                    "drop_first": self.encoding_drop_first.isChecked(),
                    "new_columns": result["new_columns"],
                    "source_column_removed": drop_source,
                    "missing_values_encoded_as_category": result["missing_count"] > 0,
                }
                summary = (
                    f"Будет создано столбцов: {len(result['new_columns'])}. Категорий: {result['category_count']}. "
                    f"Итоговое число признаков: {len(result['dataframe'].columns)}."
                )
                preview_columns = result["new_columns"]
            elif method_code == "ordinal":
                order = self.encoding_order.text().split("|")
                result = add_ordinal_column(
                    self.df, column, order, max_features=100, drop_source=drop_source
                )
                method = "Ordinal Encoding"
                parameters = {
                    "feature": column,
                    "mapping": result["mapping"],
                    "new_column": result["new_columns"][0],
                    "source_column_removed": drop_source,
                }
                summary = f"Будет создан числовой признак {result['new_columns'][0]}. Порядок: {', '.join(result['mapping'].keys())}."
                preview_columns = result["new_columns"]
            elif method_code == "binary":
                result = add_binary_columns(self.df, column, max_features=100, drop_source=drop_source)
                method = "Binary Encoding"
                parameters = {
                    "feature": column,
                    "mapping": result["mapping"],
                    "new_columns": result["new_columns"],
                    "bit_count": result["bit_count"],
                    "source_column_removed": drop_source,
                }
                summary = (
                    f"Категорий: {result['category_count']}. Будет создано двоичных столбцов: "
                    f"{result['bit_count']}. Итоговое число признаков: {len(result['dataframe'].columns)}."
                )
                preview_columns = result["new_columns"]
            elif method_code == "target":
                if self.target not in self.df.columns or not is_numeric_feature(self.df[self.target]):
                    raise ValueError("Для Target Encoding необходима числовая целевая переменная регрессии.")
                if column == self.target:
                    raise ValueError("Целевую переменную нельзя выбирать как фактор.")
                target_values = pd.to_numeric(self.df[self.target], errors="coerce")
                if target_values.notna().sum() < 2:
                    raise ValueError("В целевой переменной недостаточно числовых значений.")
                category_series = self.df[column].astype("string").fillna("(пропуск)")
                grouped = pd.DataFrame({"category": category_series, "target": target_values}).dropna(subset=["target"])
                grouped = grouped.groupby("category", dropna=False)["target"].agg(["count", "mean"]).reset_index()
                rows = [[str(category), int(count), self._format(mean)] for category, count, mean in grouped.itertuples(index=False, name=None)]
                self._set_table(self.encoding_preview_table, ["Категория", "Количество", f"Среднее {self.target}"], rows)
                self._encoding_pending_result = None
                self._encoding_pending_method = "TargetEncoder"
                self._encoding_pending_parameters = {
                    "target_column": self.target,
                    "smoothing": float(self.encoding_target_smoothing.value()),
                    "min_samples_leaf": int(self.encoding_target_min_samples.value()),
                    "n_splits": int(self.encoding_target_folds.value()),
                    "random_state": 42,
                    "drop_source": drop_source,
                    "output_column": f"{column}__target_encoded",
                    "preview_is_descriptive_only": True,
                }
                self.encoding_summary.setText(
                    "Показаны только частоты и средние значения категорий для ознакомления. Само кодирование будет "
                    "выполнено после разбиения: train — out-of-fold, validation/test — по mapping обучающей выборки. "
                    "Так целевые значения validation/test не попадут в кодировщик."
                )
                self.encoding_apply_button.setEnabled(True)
                return
            else:
                raise ValueError("Неизвестный метод кодирования.")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка кодирования", str(exc))
            self._invalidate_encoding_preview()
            return

        self._encoding_pending_result = result["dataframe"]
        self._encoding_pending_parameters = parameters
        self._encoding_pending_method = method
        preview_frame = pd.concat(
            [self.df.loc[:, [column]], result["dataframe"].loc[:, preview_columns]], axis=1
        )
        self._set_dataframe_preview(self.encoding_preview_table, preview_frame, max_rows=100)
        source_text = "Исходный фактор будет удалён из новой версии." if drop_source else "Исходный фактор останется в новой версии."
        self.encoding_summary.setText(summary + " " + source_text + " Данные пока не изменены.")
        self.encoding_apply_button.setEnabled(True)

    def _apply_encoding(self):
        if not self._encoding_pending_parameters or not self._encoding_pending_method:
            return
        column = self.encoding_feature.currentText()
        if self._encoding_pending_method == "TargetEncoder":
            try:
                step_id = self.service.save_preprocessing_plan(
                    task_id=self.task_id,
                    version_id=self.version_id,
                    method="TargetEncoder",
                    columns=[column],
                    parameters=self._encoding_pending_parameters,
                )
            except Exception as exc:
                QMessageBox.critical(self, "Не удалось сохранить план Target Encoding", str(exc))
                return
            self._refresh_encoding_plans()
            self._save_eda(
                "План Target Encoding",
                {**self._encoding_pending_parameters, "feature": column, "prep_step_id": step_id},
                feature_id=self.feature_ids.get(column),
                target_feature_id=self.feature_ids.get(self.target),
                conclusion="План сохранён. Кодирование будет выполнено после разбиения данных с OOF для train и mapping только по train для validation/test.",
            )
            self._invalidate_encoding_preview()
            QMessageBox.information(
                self, "План кодирования сохранён",
                f"Target Encoding сохранён (шаг №{step_id}). Он ожидает разбиения данных и не изменяет текущую версию."
            )
            return

        drop_source = bool(self._encoding_pending_parameters.get("source_column_removed", False))
        confirmation = (
            f"Применить {self._encoding_pending_method} и создать новую версию? "
            + ("Исходный фактор будет удалён только из новой версии; предыдущие версии останутся доступными." if drop_source
               else "Исходный фактор останется в новой версии.")
        )
        answer = QMessageBox.question(
            self, "Подтверждение кодирования", confirmation,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._pending_result = self._encoding_pending_result
        self._pending_operation_type = "Кодирование категориального признака"
        self._pending_feature_id = self.feature_ids.get(column)
        self._pending_method = self._encoding_pending_method
        self._pending_parameters = self._encoding_pending_parameters
        new_columns = self._encoding_pending_parameters.get("new_columns", [self._encoding_pending_parameters.get("new_column", "")])
        self._pending_result_text = "Созданы признаки: " + ", ".join(str(name) for name in new_columns if name)
        if drop_source:
            self._pending_result_text += f". Исходный фактор «{column}» исключён из новой версии."
        self._start_version_save()

    def _refresh_encoding_plans(self):
        if not hasattr(self, "encoding_plans_table"):
            return
        plans = self.service.list_preprocessing_plans(self.task_id, self.version_id)
        rows = []
        for plan in plans:
            if plan["method"] != "TargetEncoder":
                continue
            parameters = plan.get("parameters", {})
            rows.append([
                plan["step_id"], plan["method"], ", ".join(parameters.get("columns", [])),
                "Применён" if plan["applied"] else "Ожидает разбиения",
            ])
        self._set_table(self.encoding_plans_table, ["ID шага", "Метод", "Признаки", "Статус"], rows)

    def _selected_scaling_columns(self) -> list[str]:
        selected = []
        for index in range(self.scaling_features.count()):
            item = self.scaling_features.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return selected

    def _invalidate_scaling_preview(self, *_):
        if hasattr(self, "scaling_save_button"):
            self.scaling_save_button.setEnabled(False)
        if hasattr(self, "scaling_preview_table"):
            self.scaling_preview_table.setModel(QStandardItemModel(self.scaling_preview_table))

    def _preview_scaling(self):
        columns = self._selected_scaling_columns()
        method = self.scaling_method.currentText()
        try:
            preview = preview_scaling(self.df, columns, method, preview_rows=100)
        except Exception as exc:
            QMessageBox.warning(self, "Предпросмотр масштабирования", str(exc))
            return
        self._set_dataframe_preview(self.scaling_preview_table, preview, max_rows=100)
        self.scaling_summary.setText(
            f"Предпросмотр метода {method} рассчитан на первых {len(preview)} строках. "
            "Эти значения не записываются в датасет. Сохранение создаст отложенный план, "
            "который будет обучен только на обучающей выборке."
        )
        self.scaling_save_button.setEnabled(True)

    def _save_scaling_plan(self):
        columns = self._selected_scaling_columns()
        if not columns:
            QMessageBox.warning(self, "Не выбраны признаки", "Отметьте хотя бы один числовой фактор.")
            return
        method = self.scaling_method.currentText()
        try:
            step_id = self.service.save_preprocessing_plan(
                task_id=self.task_id,
                version_id=self.version_id,
                method=method,
                columns=columns,
                parameters={"preview_rows": 100, "preview_is_not_model_fit": True},
            )
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось сохранить план", str(exc))
            return
        self._refresh_scaling_plans()
        self.scaling_save_button.setEnabled(False)
        self._save_eda(
            "План масштабирования",
            {"method": method, "columns": columns, "fit_scope": "train_only", "prep_step_id": step_id},
            conclusion="План сохранён и ожидает разбиения данных; scaler будет обучен только на обучающей выборке.",
        )
        QMessageBox.information(
            self, "Настройки сохранены",
            f"План масштабирования сохранён (шаг №{step_id}). Он будет применён после разбиения данных, "
            "без обучения scaler на валидационной и тестовой выборках."
        )

    def _refresh_scaling_plans(self):
        plans = self.service.list_preprocessing_plans(self.task_id, self.version_id)
        rows = []
        for plan in plans:
            if plan["method"] == "TargetEncoder":
                continue
            parameters = plan.get("parameters", {})
            rows.append([
                plan["step_id"], plan["method"], ", ".join(parameters.get("columns", [])),
                "Применён" if plan["applied"] else "Ожидает разбиения",
            ])
        self._set_table(
            self.scaling_plans_table,
            ["ID шага", "Метод", "Признаки", "Статус"],
            rows,
        )

    def _type_source_changed(self, _column: str):
        self._type_target_changed(self.type_target.currentText())
        self._invalidate_type_preview()

    def _type_target_changed(self, target_type: str):
        source = self.type_source.currentText() if hasattr(self, "type_source") else ""
        suffixes = {
            "Числовой": "numeric", "Категориальный": "category",
            "Логический": "boolean", "Дата и время": "datetime",
        }
        if source and hasattr(self, "type_output_name"):
            self.type_output_name.setText(f"{source}__{suffixes.get(target_type, 'converted')}")
        self._invalidate_type_preview()

    def _invalidate_type_preview(self, *_):
        self._type_pending_result = None
        if hasattr(self, "type_apply_button"):
            self.type_apply_button.setEnabled(False)

    def _preview_type_conversion(self):
        column = self.type_source.currentText()
        target_type = self.type_target.currentText()
        output_name = self.type_output_name.text().strip()
        if not column:
            return
        try:
            result = convert_feature_type(self.df, column, target_type, output_name)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка преобразования типа", str(exc))
            self._invalidate_type_preview()
            return
        self._type_pending_result = result["dataframe"]
        self._type_pending_parameters = {
            "source_feature": column,
            "target_type": target_type,
            "output_column": result["new_column"],
            "source_column_preserved": True,
        }
        self._set_dataframe_preview(
            self.type_preview_table,
            result["dataframe"].loc[:, [column, result["new_column"]]],
            max_rows=100,
        )
        self.type_summary.setText(
            f"Будет создан столбец {result['new_column']} с типом «{target_type}». "
            f"Пропусков в новом столбце: {result['missing_count']}. Исходный признак не изменён."
        )
        self.type_apply_button.setEnabled(True)

    def _apply_type_conversion(self):
        if self._type_pending_result is None:
            return
        answer = QMessageBox.question(
            self, "Подтверждение преобразования",
            "Добавить преобразованный столбец и создать новую версию? Исходный столбец сохранится.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        source = self.type_source.currentText()
        self._pending_result = self._type_pending_result
        self._pending_operation_type = "Преобразование типа данных"
        self._pending_feature_id = self.feature_ids.get(source)
        self._pending_method = f"Преобразование в тип «{self.type_target.currentText()}»"
        self._pending_parameters = self._type_pending_parameters
        self._pending_result_text = f"Создан новый столбец {self._type_pending_parameters['output_column']}."
        self._start_version_save()

    def _refresh_preprocessing_controls(self):
        categorical_columns = [
            str(column) for column in self.df.columns
            if not is_numeric_feature(self.df[column])
            and not pd.api.types.is_datetime64_any_dtype(self.df[column].dtype)
            and str(column) != self.target
        ]
        current_encoding = self.encoding_feature.currentText()
        self.encoding_feature.blockSignals(True)
        self.encoding_feature.clear()
        self.encoding_feature.addItems(categorical_columns)
        if current_encoding in categorical_columns:
            self.encoding_feature.setCurrentText(current_encoding)
        self.encoding_feature.blockSignals(False)
        self.encoding_feature.setEnabled(bool(categorical_columns))
        self.encoding_preview_button.setEnabled(bool(categorical_columns))
        self._update_encoding_category_hint(self.encoding_feature.currentText())
        self._invalidate_encoding_preview()

        current_type = self.type_source.currentText()
        self.type_source.blockSignals(True)
        self.type_source.clear()
        self.type_source.addItems([str(column) for column in self.df.columns])
        if current_type in self.df.columns:
            self.type_source.setCurrentText(current_type)
        self.type_source.blockSignals(False)
        self.type_source.setEnabled(not self.df.empty)
        self._type_target_changed(self.type_target.currentText())

        selected_before = set(self._selected_scaling_columns()) if hasattr(self, "scaling_features") else set()
        self.scaling_features.clear()
        numeric_columns = [
            str(column) for column in self.df.columns
            if is_numeric_feature(self.df[column]) and str(column) != self.target
        ]
        for column in numeric_columns:
            item = QListWidgetItem(column)
            item.setData(Qt.ItemDataRole.UserRole, column)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked if column in selected_before else Qt.CheckState.Unchecked)
            self.scaling_features.addItem(item)
        self._invalidate_scaling_preview()
        self._refresh_scaling_plans()
        self._refresh_encoding_plans()

    def _build_correlations_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        controls_card, controls_layout = self._card("Корреляционный анализ")
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Метод:") )
        self.correlation_method = QComboBox()
        self.correlation_method.addItem("Пирсона", "pearson")
        self.correlation_method.addItem("Спирмена", "spearman")
        controls.addWidget(self.correlation_method)
        self.correlation_button = QPushButton("Рассчитать корреляции")
        self.correlation_button.setObjectName("PrimaryButton")
        self.correlation_button.clicked.connect(self._calculate_correlations)
        controls.addWidget(self.correlation_button)
        controls.addStretch(1)
        controls_layout.addLayout(controls)
        self.correlation_summary = QLabel("Метод выбирает пользователь. Корреляция сама по себе не доказывает причинно-следственную связь.")
        self.correlation_summary.setWordWrap(True)
        self.correlation_summary.setObjectName("Muted")
        controls_layout.addWidget(self.correlation_summary)
        layout.addWidget(controls_card)
        table_card, table_layout = self._card("Корреляционная матрица")
        self.correlation_table = QTableView()
        self._configure_table(self.correlation_table)
        table_layout.addWidget(self.correlation_table)
        layout.addWidget(table_card, 2)
        recommendation_card, recommendation_layout = self._card("Рекомендации по признакам")
        self.recommendations_table = QTableView()
        self._configure_table(self.recommendations_table)
        recommendation_layout.addWidget(self.recommendations_table)
        recommendation_note = QLabel(
            "Подсказки основаны на корреляции с целью и взаимной корреляции факторов. "
            "Они не выбирают признаки автоматически и не доказывают причинно-следственную связь."
        )
        recommendation_note.setWordWrap(True)
        recommendation_note.setObjectName("Muted")
        recommendation_layout.addWidget(recommendation_note)
        layout.addWidget(recommendation_card, 1)
        return page

    def _build_history_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        info_card, info_layout = self._card("История подготовки данных")
        info = QLabel(
            "Каждая подтверждённая операция создаёт отдельную версию. Исходная версия и предыдущие "
            "результаты не перезаписываются. Вы можете открыть любую сохранённую версию."
        )
        info.setWordWrap(True)
        info.setObjectName("Muted")
        info_layout.addWidget(info)
        self.history_open_button = QPushButton("Открыть выбранную версию")
        self.history_open_button.setObjectName("PrimaryButton")
        self.history_open_button.clicked.connect(self._open_selected_version)
        info_layout.addWidget(self.history_open_button, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(info_card)

        table_card, table_layout = self._card("Сохранённые версии и операции")
        self.history_table = QTableView()
        self._configure_table(self.history_table)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.doubleClicked.connect(lambda _index: self._open_selected_version())
        table_layout.addWidget(self.history_table)
        layout.addWidget(table_card, 1)
        return page

    def _refresh_all(self):
        self.version_label.setText(f"Текущая версия: {self.version_name} · ID версии: {self.version_id}")
        self._refresh_overview()
        self._refresh_missing_controls()
        self._refresh_duplicates()
        self._refresh_plot_controls()
        self._refresh_preprocessing_controls()
        self._refresh_history()
        self.correlation_table.setModel(QStandardItemModel(self.correlation_table))
        self.recommendations_table.setModel(QStandardItemModel(self.recommendations_table))
        self.correlation_summary.setText(
            "Метод выбирает пользователь. Корреляция сама по себе не доказывает причинно-следственную связь."
        )
        self.figure.clear()
        self.canvas.draw_idle()
        self._clear_pending()

    def _refresh_overview(self):
        numeric_count = sum(is_numeric_feature(self.df[column]) for column in self.df.columns)
        categorical_count = len(self.df.columns) - numeric_count
        self.overview_summary.setText(
            f"Объектов: {len(self.df):,}    Признаков: {len(self.df.columns)}    "
            f"Числовых: {numeric_count}    Категориальных: {categorical_count}    "
            f"Пропусков: {int(self.df.isna().sum().sum()):,}    "
            f"Полных дубликатов: {int(self.df.duplicated().sum()):,}    Цель: {self.target}"
            .replace(",", " ")
        )
        rows = []
        for column in self.df.columns:
            series = self.df[column]
            missing = int(series.isna().sum())
            unique = int(series.nunique(dropna=True))
            if is_numeric_feature(series):
                dtype = "Числовой"
                if series.notna().any():
                    clean = pd.to_numeric(series, errors="coerce")
                    minimum, maximum = self._format(clean.min()), self._format(clean.max())
                    mean, median = self._format(clean.mean()), self._format(clean.median())
                    std = self._format(clean.std())
                else:
                    minimum = maximum = mean = median = std = "—"
            else:
                minimum = maximum = mean = median = std = "—"
                if pd.api.types.is_bool_dtype(series.dtype):
                    dtype = "Логический"
                elif pd.api.types.is_datetime64_any_dtype(series.dtype):
                    dtype = "Дата и время"
                else:
                    dtype = "Категориальный"
            rows.append([
                str(column), dtype, missing,
                f"{missing / max(1, len(self.df)) * 100:.2f}", unique,
                minimum, maximum, mean, median, std,
            ])
        self._set_table(
            self.overview_table,
            ["Признак", "Тип", "Пропуски", "% пропусков", "Уникальные", "Минимум", "Максимум", "Среднее", "Медиана", "Ст. отклонение"],
            rows,
        )

    def _refresh_missing_controls(self):
        summary = missing_values_summary(self.df)
        model = QStandardItemModel(self.missing_columns)
        model.setHorizontalHeaderLabels(["Выбрать", "Признак", "Количество", "% пропусков", "Тип данных"])
        for row in summary:
            checkbox = QStandardItem("")
            checkbox.setCheckable(True)
            checkbox.setCheckState(Qt.CheckState.Unchecked)
            checkbox.setEditable(False)
            checkbox.setData(row["feature"], Qt.ItemDataRole.UserRole)
            values = [row["feature"], row["missing_count"], f"{row['missing_percent']:.2f}", row["data_type"]]
            items = [checkbox]
            for value in values:
                item = QStandardItem(str(value))
                item.setEditable(False)
                items.append(item)
            model.appendRow(items)
        model.itemChanged.connect(self._missing_selection_changed)
        self.missing_columns.setModel(model)
        self.missing_columns.resizeColumnsToContents()
        self._missing_selection_changed()
        self.missing_result_label.setText(
            "Пропусков в текущей версии нет." if not summary else "Отметьте один или несколько признаков и выберите способ обработки."
        )
        self.missing_preview_button.setEnabled(bool(summary))
        self.missing_preview_table.setModel(QStandardItemModel(self.missing_preview_table))

    def _selected_missing_columns(self) -> list[str]:
        result = []
        model = self.missing_columns.model()
        if model is None:
            return result
        for row in range(model.rowCount()):
            checkbox = model.item(row, 0)
            if checkbox.checkState() == Qt.CheckState.Checked:
                result.append(str(checkbox.data(Qt.ItemDataRole.UserRole)))
        return result

    def _missing_selection_changed(self, *_):
        selected = self._selected_missing_columns()
        methods = available_missing_methods(self.df, selected) if selected else []
        current = self.missing_method.currentText()
        self.missing_method.blockSignals(True)
        self.missing_method.clear()
        self.missing_method.addItems(methods)
        if current in methods:
            self.missing_method.setCurrentText(current)
        self.missing_method.blockSignals(False)
        self._missing_method_changed(self.missing_method.currentText())
        self.missing_preview_button.setEnabled(bool(selected))
        self.missing_apply_button.setEnabled(False)

    def _missing_method_changed(self, method: str):
        needs_value = method in {"Заполнить заданным числом", "Заполнить заданной категорией"}
        self.missing_value.setVisible(needs_value)
        self.missing_value_label.setVisible(needs_value)
        self.missing_apply_button.setEnabled(False)

    def _preview_missing(self):
        selected = self._selected_missing_columns()
        try:
            value = self.missing_value.text() if self.missing_value.isVisible() else None
            preview = preview_missing_operation(self.df, selected, self.missing_method.currentText(), value)
        except Exception as exc:
            QMessageBox.warning(self, "Невозможно обработать пропуски", str(exc))
            return
        self._pending_result = preview["dataframe"]
        self._pending_operation_type = "Обработка пропусков"
        self._pending_feature_id = self.feature_ids.get(selected[0]) if len(selected) == 1 else None
        self._pending_method = self.missing_method.currentText()
        self._pending_parameters = {"columns": selected, "value": value}
        if self._pending_method == "Удалить строки":
            details = f"Будет удалено строк: {preview['removed_rows']:,}."
        else:
            details = f"Будет заполнено ячеек: {preview['filled_values']:,}."
        self._pending_result_text = details
        self.missing_result_label.setText(
            f"{details} Строк до операции: {preview['row_count_before']:,}; после: {preview['row_count_after']:,}. "
            f"Оставшихся пропусков в выбранных признаках: {preview['remaining_missing']:,}. "
            "Данные пока не изменены."
            .replace(",", " ")
        )
        affected_mask = self.df[selected].isna().any(axis=1)
        if self.missing_method.currentText() == "Удалить строки":
            affected_preview = self.df.loc[affected_mask]
        else:
            affected_preview = self._pending_result.loc[affected_mask]
        self._set_dataframe_preview(self.missing_preview_table, affected_preview, max_rows=100)
        self.missing_apply_button.setEnabled(
            preview["row_count_after"] > 0
            and (preview["removed_rows"] > 0 or preview["filled_values"] > 0)
        )
        self._save_eda(
            "Анализ пропусков",
            {"columns": selected, "method": self._pending_method, "value": value,
             "affected_rows": preview["affected_rows"], "remaining_missing": preview["remaining_missing"]},
            feature_id=self._pending_feature_id,
            conclusion=details,
        )

    def _apply_missing(self):
        if self._pending_result is None:
            return
        answer = QMessageBox.question(
            self, "Подтверждение обработки",
            "Применить выбранную операцию? Будет создана новая версия данных. Исходная версия останется без изменений.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._start_version_save()

    def _refresh_duplicates(self):
        count = int(self.df.duplicated().sum())
        self.duplicates_summary.setText(
            f"Найдено полных повторных строк: {count:,}. Первая встреча каждой строки считается оригинальной и сохраняется. "
            "Удаление выполняется только после подтверждения и создаёт новую версию."
            .replace(",", " ")
        )
        self.duplicates_preview_button.setEnabled(count > 0)
        self.duplicates_remove_button.setEnabled(count > 0)
        self.duplicates_table.setModel(QStandardItemModel(self.duplicates_table))

    def _show_duplicates(self):
        rows = duplicate_rows(self.df)
        self._set_dataframe_preview(self.duplicates_table, rows)
        self._save_eda(
            "Поиск полных дубликатов",
            {"duplicate_count": int(len(rows)), "keep": "first"},
            conclusion=f"Найдено повторных строк: {len(rows)}.",
        )

    def _remove_duplicates(self):
        result = remove_duplicate_rows(self.df)
        if result["duplicate_count"] == 0:
            QMessageBox.information(self, "Дубликаты не найдены", "В текущей версии нет полных дубликатов.")
            return
        answer = QMessageBox.question(
            self, "Подтверждение удаления",
            (
                f"Удалить {result['duplicate_count']:,} повторных строк и создать новую версию данных?\n"
                "Исходная версия останется без изменений."
            ).replace(",", " "),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._pending_result = result["dataframe"]
        self._pending_operation_type = "Обработка дубликатов"
        self._pending_feature_id = None
        self._pending_method = "Удаление полных дубликатов (keep=first)"
        self._pending_parameters = {"keep": "first", "removed_rows": result["duplicate_count"]}
        self._pending_result_text = f"Удалено повторных строк: {result['duplicate_count']}."
        self._start_version_save()

    def _refresh_history(self):
        entries = self.service.list_versions(self.task_id)
        rows = []
        model = QStandardItemModel(self.history_table)
        headers = [
            "ID", "Название версии", "Тип", "Строк", "Признаков", "Пропусков",
            "Дубликатов", "Операция", "Метод", "Результат",
        ]
        model.setHorizontalHeaderLabels(headers)
        for entry in entries:
            values = [
                entry["version_id"], entry["name"], entry["version_type"], entry["row_count"],
                entry["feature_count"], entry["missing_count"], entry["duplicate_count"],
                entry.get("operation_type") or "—", entry.get("method") or "—", entry.get("result") or "—",
            ]
            items = []
            for value in values:
                item = QStandardItem(str(value))
                item.setEditable(False)
                items.append(item)
            items[0].setData(int(entry["version_id"]), Qt.ItemDataRole.UserRole)
            model.appendRow(items)
        self.history_table.setModel(model)
        self.history_table.resizeColumnsToContents()
        self.history_open_button.setEnabled(bool(entries))

    def _open_selected_version(self):
        selection = self.history_table.selectionModel()
        if selection is None or not selection.selectedRows():
            QMessageBox.information(self, "Версия не выбрана", "Выберите строку с нужной версией данных.")
            return
        row_index = selection.selectedRows()[0].row()
        version_id = int(self.history_table.model().item(row_index, 0).data(Qt.ItemDataRole.UserRole))
        if version_id == self.version_id:
            QMessageBox.information(self, "Версия уже открыта", "Эта версия уже является текущей.")
            return
        if self._pending_result is not None:
            answer = QMessageBox.question(
                self, "Сброс предварительного результата",
                "Есть предварительный результат, который ещё не сохранён. Переключиться на другую версию и сбросить его?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            dataframe, version_name = self.service.load_version_dataframe(self.task_id, version_id)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось открыть версию", str(exc))
            return
        self.df = dataframe.copy(deep=True)
        self.version_id = version_id
        self.version_name = version_name
        self.feature_ids = self.service.list_feature_ids(self.task_id, self.version_id)
        self._refresh_all()
        self.version_changed.emit(self.df, self.version_id, self.version_name)
        QMessageBox.information(self, "Версия открыта", f"Текущая версия: {version_name}")

    def _refresh_plot_controls(self):
        columns = [str(column) for column in self.df.columns]
        self.plot_feature.blockSignals(True)
        self.plot_feature.clear()
        self.plot_feature.addItems(columns)
        if self.target in columns:
            self.plot_feature.setCurrentText(self.target)
        self.plot_feature.blockSignals(False)

        numeric_columns = [str(column) for column in self.df.columns if is_numeric_feature(self.df[column])]
        self.plot_target.clear()
        self.plot_target.addItems(numeric_columns)
        if self.target in numeric_columns:
            self.plot_target.setCurrentText(self.target)
        self._plot_feature_changed(self.plot_feature.currentText())

    def _plot_feature_changed(self, column: str):
        self.plot_type.clear()
        if not column or column not in self.df.columns:
            return
        if is_numeric_feature(self.df[column]):
            self.plot_type.addItems([
                "histplot", "boxplot", "scatterplot", "lineplot", "heatmap",
            ])
        else:
            self.plot_type.addItems([
                "countplot", "barplot", "heatmap",
            ])
        self.plot_target.setEnabled(self.plot_type.currentText() in {"scatterplot", "barplot"})

    def _plot_type_changed(self, plot_type: str):
        self.plot_target.setEnabled(plot_type in {"scatterplot", "barplot"})

    def _draw_plot(self):
        column = self.plot_feature.currentText()
        plot_type = self.plot_type.currentText()
        if not plot_type:
            return
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        parameters: dict[str, Any] = {"feature": column, "plot_function": plot_type}
        feature_id = self.feature_ids.get(column) if column else None
        target_feature_id = self.feature_ids.get(self.target)
        try:
            if plot_type == "histplot":
                values = pd.to_numeric(self.df[column], errors="coerce").dropna()
                if values.empty:
                    raise ValueError("В признаке нет числовых значений.")
                sns.histplot(x=values, bins=30, color="#4C72B0", ax=axis)
                axis.set_xlabel(column)
                axis.set_ylabel("Частота")
                parameters["bins"] = 30
            elif plot_type == "boxplot":
                values = pd.to_numeric(self.df[column], errors="coerce").dropna()
                if values.empty:
                    raise ValueError("В признаке нет числовых значений.")
                sns.boxplot(y=values, color="#55A868", ax=axis)
                axis.set_ylabel(column)
            elif plot_type == "scatterplot":
                target_column = self.plot_target.currentText()
                if not target_column:
                    raise ValueError("Выберите числовой целевой признак для оси Y.")
                pair = self.df[[column, target_column]].apply(pd.to_numeric, errors="coerce").dropna()
                if pair.empty:
                    raise ValueError("Нет пар наблюдений без пропусков для построения графика.")
                if len(pair) > 10000:
                    pair = pair.sample(10000, random_state=42)
                sns.scatterplot(data=pair, x=column, y=target_column, color="#4C72B0", alpha=0.35, s=12, ax=axis)
                axis.set_xlabel(column)
                axis.set_ylabel(target_column)
                parameters.update({"target": target_column, "displayed_points": len(pair), "max_points": 10000})
                target_feature_id = self.feature_ids.get(target_column)
            elif plot_type == "countplot":
                plot_data = self.df[[column]].copy()
                plot_data[column] = plot_data[column].fillna("(пропуск)").astype(str)
                order = plot_data[column].value_counts().head(20).index.tolist()
                plot_data = plot_data.loc[plot_data[column].isin(order)]
                if plot_data.empty:
                    raise ValueError("Нет значений для построения графика.")
                sns.countplot(data=plot_data, x=column, order=order, color="#4C72B0", ax=axis)
                axis.set_xlabel(column)
                axis.set_ylabel("Количество")
                axis.tick_params(axis="x", labelrotation=35)
                parameters["displayed_categories"] = len(order)
            elif plot_type == "barplot":
                target_column = self.plot_target.currentText()
                if not target_column:
                    raise ValueError("Выберите числовой целевой признак.")
                grouped = self.df.groupby(column, dropna=False)[target_column].mean().sort_values(ascending=False).head(20)
                if grouped.empty:
                    raise ValueError("Нет групп, для которых можно рассчитать среднее значение цели.")
                plot_data = pd.DataFrame({column: grouped.index.astype(str), target_column: grouped.values})
                sns.barplot(data=plot_data, x=column, y=target_column, order=plot_data[column].tolist(), color="#55A868", ax=axis)
                axis.set_xlabel(column)
                axis.set_ylabel(f"Среднее {target_column}")
                axis.tick_params(axis="x", labelrotation=35)
                parameters.update({"target": target_column, "aggregation": "mean", "displayed_categories": len(grouped)})
                target_feature_id = self.feature_ids.get(target_column)
            elif plot_type == "lineplot":
                values = pd.to_numeric(self.df[column], errors="coerce").dropna()
                if values.empty:
                    raise ValueError("В признаке нет числовых значений.")
                if len(values) > 10000:
                    values = values.iloc[::max(1, len(values) // 10000)]
                sns.lineplot(x=values.index, y=values.values, estimator=None, errorbar=None, linewidth=0.8, color="#DD8452", ax=axis)
                axis.set_xlabel("Индекс строки")
                axis.set_ylabel(column)
                parameters["displayed_points"] = len(values)
            elif plot_type == "heatmap":
                corr = correlation_matrix(self.df, "pearson")
                sns.heatmap(corr, vmin=-1, vmax=1, cmap="coolwarm", ax=axis, cbar=True)
                axis.set_xticklabels(axis.get_xticklabels(), rotation=75, ha="right")
                parameters["method"] = "pearson"
                feature_id = None
            else:
                raise ValueError(f"Неизвестный тип графика: {plot_type}.")
            axis.set_title(plot_type)
            self.figure.tight_layout()
            self.canvas.draw_idle()
        except Exception as exc:
            self.figure.clear()
            self.canvas.draw_idle()
            QMessageBox.warning(self, "Не удалось построить график", str(exc))
            return

        plot_dir = self.project_root / "artifacts" / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_path = plot_dir / f"eda_{uuid.uuid4().hex[:12]}.png"
        self.figure.savefig(plot_path, dpi=140, bbox_inches="tight")
        self._save_eda(
            "Визуализация данных", parameters,
            feature_id=feature_id, target_feature_id=target_feature_id,
            chart_type=plot_type, result_path=str(plot_path),
            conclusion=f"Построен график функцией {plot_type}.",
        )

    def _calculate_correlations(self):
        method = self.correlation_method.currentData()
        try:
            corr = correlation_matrix(self.df, method)
        except Exception as exc:
            QMessageBox.warning(self, "Корреляционный анализ", str(exc))
            return
        rows = []
        for index in corr.index:
            rows.append([str(index)] + [self._format(corr.loc[index, column]) for column in corr.columns])
        self._set_table(self.correlation_table, ["Признак"] + [str(c) for c in corr.columns], rows)

        recommendations = correlation_recommendations(corr, self.target)
        recommendation_rows = [
            [item["feature"], f"{item['correlation']:.4f}", item["recommendation"], item["reason"]]
            for item in recommendations
        ]
        self._set_table(
            self.recommendations_table,
            ["Фактор", "Корреляция с целью", "Рекомендация", "Обоснование"],
            recommendation_rows,
        )
        if self.target in corr.columns:
            target_corr = corr[self.target].drop(labels=[self.target], errors="ignore").dropna()
            ordered = target_corr.reindex(target_corr.abs().sort_values(ascending=False).index)
            if ordered.empty:
                target_text = f"Для цели «{self.target}» корреляции не рассчитаны из-за недостатка пар наблюдений."
            else:
                strongest = ordered.index[0]
                target_text = (
                    f"Наиболее сильная по модулю корреляция с целью «{self.target}»: "
                    f"{strongest} (r = {ordered.iloc[0]:.4f}, {correlation_strength(ordered.iloc[0]).lower()} связь). "
                    f"Порог рекомендации кандидата: |r| >= 0.30; сигнал возможной мультиколлинеарности: |r| >= 0.80."
                )
        else:
            target_text = f"Целевой признак «{self.target}» не вошёл в матрицу числовых признаков."
        self.correlation_summary.setText(
            f"Метод: {'Пирсона' if method == 'pearson' else 'Спирмена'}. {target_text} "
            "Рекомендации являются подсказками для ручного отбора, а не автоматическим выбором факторов."
        )
        safe_matrix = corr.astype(object).where(pd.notna(corr), None).to_dict()
        self._save_eda(
            "Корреляционный анализ",
            {"method": method, "matrix": safe_matrix, "recommendations": recommendations},
            target_feature_id=self.feature_ids.get(self.target),
            conclusion=target_text,
        )

    def _set_dataframe_preview(self, view: QTableView, dataframe: pd.DataFrame, max_rows: int = 200):
        preview = dataframe.head(max_rows)
        model = QStandardItemModel(view)
        model.setHorizontalHeaderLabels([str(column) for column in preview.columns])
        for row in preview.itertuples(index=False, name=None):
            items = []
            for value in row:
                if pd.isna(value):
                    text = "—"
                else:
                    text = str(value)
                    if len(text) > 60:
                        text = text[:57] + "…"
                item = QStandardItem(text)
                item.setEditable(False)
                items.append(item)
            model.appendRow(items)
        view.setModel(model)
        view.resizeColumnsToContents()

    def _save_eda(
        self,
        analysis_type: str,
        parameters: dict[str, Any],
        feature_id: int | None = None,
        target_feature_id: int | None = None,
        chart_type: str | None = None,
        result_path: str | None = None,
        conclusion: str | None = None,
    ):
        try:
            self.service.save_eda_result(
                task_id=self.task_id,
                version_id=self.version_id,
                analysis_type=analysis_type,
                method_parameters=parameters,
                feature_id=feature_id,
                target_feature_id=target_feature_id,
                chart_type=chart_type,
                result_path=result_path,
                conclusion=conclusion,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить результат ИАД", str(exc))

    def _clear_pending(self):
        self._pending_result = None
        self._pending_parameters = None
        self._pending_operation_type = ""
        self._pending_feature_id = None
        self._pending_method = ""
        self._pending_result_text = ""
        if hasattr(self, "missing_apply_button"):
            self.missing_apply_button.setEnabled(False)
        self._encoding_pending_result = None
        self._encoding_pending_parameters = None
        self._encoding_pending_method = ""
        self._type_pending_result = None
        self._type_pending_parameters = None
        if hasattr(self, "encoding_apply_button"):
            self.encoding_apply_button.setEnabled(False)
        if hasattr(self, "type_apply_button"):
            self.type_apply_button.setEnabled(False)

    def _start_version_save(self):
        if self._pending_result is None or self.operation_worker is not None:
            return
        self.sections.setEnabled(False)
        self.progress = QProgressDialog("Сохранение новой версии данных…", None, 0, 0, self)
        self.progress.setWindowTitle("Подготовка данных")
        self.progress.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress.setMinimumDuration(0)
        self.progress.show()
        self.operation_worker = VersionSaveWorker(
            service=self.service,
            task_id=self.task_id,
            input_version_id=self.version_id,
            dataframe=self._pending_result,
            operation_type=self._pending_operation_type,
            feature_id=self._pending_feature_id,
            method=self._pending_method,
            parameters=self._pending_parameters or {},
            result_text=self._pending_result_text,
        )
        self.operation_worker.status.connect(self._set_progress_status)
        self.operation_worker.succeeded.connect(self._version_saved)
        self.operation_worker.failed.connect(self._version_save_failed)
        self.operation_worker.finished.connect(self._version_save_finished)
        self.operation_worker.start()

    def _set_progress_status(self, message: str):
        if self.progress:
            self.progress.setLabelText(message)

    def _version_saved(self, result: ProcessedVersionResult):
        self.df = result.dataframe
        self.version_id = result.version_id
        self.version_name = result.version_name
        self.feature_ids = self.service.list_feature_ids(self.task_id, self.version_id)
        self._refresh_all()
        self.version_changed.emit(self.df, self.version_id, self.version_name)
        QMessageBox.information(
            self, "Версия данных создана",
            f"{result.version_name}\nСтрок: {result.row_count:,}\nПропусков: {result.missing_count:,}\n"
            f"Полных дубликатов: {result.duplicate_count:,}".replace(",", " "),
        )

    def _version_save_failed(self, message: str):
        QMessageBox.critical(self, "Ошибка сохранения версии", message)

    def _version_save_finished(self):
        if self.progress:
            self.progress.close()
            self.progress = None
        self.sections.setEnabled(True)
        self.operation_worker = None
        self._clear_pending()

    def closeEvent(self, event):
        if self.operation_worker is not None and self.operation_worker.isRunning():
            QMessageBox.warning(
                self, "Операция выполняется",
                "Дождитесь завершения сохранения новой версии данных перед закрытием окна.",
            )
            event.ignore()
            return
        event.accept()
