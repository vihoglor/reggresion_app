from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QFrame,
    QTableView, QHeaderView, QPushButton, QComboBox, QDoubleSpinBox,
    QPlainTextEdit, QMessageBox, QSizePolicy, QAbstractItemView, QScrollArea,
)

from database.db import Database
from services.dataset_service import DatasetService
from services.factor_analysis import analyze_factor_correlations, numeric_factor_names, test_correlation_hypothesis


class FactorsTab(QWidget):
    selection_saved = Signal(object)

    """Ручной выбор числовых/закодированных факторов и проверка корреляционных гипотез."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        target: str,
        database: Database,
        service: DatasetService,
        task_id: int,
        version_id: int,
        version_name: str,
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
        self.project_root = Path(project_root)
        self._building_model = False
        self._analysis_rows: list[dict[str, Any]] = []
        self._build_ui()
        self._refresh_all()

    @staticmethod
    def _card(title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)
        if title:
            heading = QLabel(title)
            heading.setObjectName("SectionTitle")
            layout.addWidget(heading)
        return frame, layout

    @staticmethod
    def _configure_table(view: QTableView):
        view.setAlternatingRowColors(True)
        view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        view.verticalHeader().setVisible(False)
        view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        view.horizontalHeader().setStretchLastSection(True)
        view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        outer.addWidget(scroll)
        scroll.setWidget(content)

        self.version_label = QLabel()
        self.version_label.setObjectName("Muted")
        root.addWidget(self.version_label)

        intro_card, intro_layout = self._card("Отбор факторов для множественной линейной регрессии")
        self.intro_label = QLabel(
            "В анализ включаются числовые признаки и категориальные признаки после кодирования. "
            "Незакодированные текстовые категории здесь не проверяются. Если числовой столбец является кодом категории или ID, "
            "сначала преобразуйте его в категориальный на вкладке «ИАД → Подготовка → Типы данных», затем выполните кодирование. "
            "Для Ordinal Encoding корреляция зависит от заданного порядка категорий; биты Binary Encoding не задают естественный порядок, "
            "поэтому их связь с целью следует интерпретировать осторожно. Корреляция не доказывает причинность и не выбирает факторы автоматически."
        )
        self.intro_label.setWordWrap(True)
        self.intro_label.setObjectName("Muted")
        intro_layout.addWidget(self.intro_label)
        root.addWidget(intro_card)

        analysis_card, analysis_layout = self._card("Корреляционный анализ и ручной выбор")
        controls = QHBoxLayout()
        self.calculate_button = QPushButton("Рассчитать корреляции Пирсона и Спирмена")
        self.calculate_button.setObjectName("PrimaryButton")
        self.calculate_button.clicked.connect(self._calculate_correlations)
        controls.addWidget(self.calculate_button)
        self.save_selection_button = QPushButton("Сохранить выбранные факторы")
        self.save_selection_button.clicked.connect(self._save_selection)
        controls.addWidget(self.save_selection_button)
        controls.addStretch(1)
        analysis_layout.addLayout(controls)

        self.analysis_summary = QLabel()
        self.analysis_summary.setWordWrap(True)
        self.analysis_summary.setObjectName("Muted")
        analysis_layout.addWidget(self.analysis_summary)

        self.factor_table = QTableView()
        self._configure_table(self.factor_table)
        self.factor_table.setMinimumHeight(250)
        analysis_layout.addWidget(self.factor_table, 1)
        self.selection_status = QLabel()
        self.selection_status.setObjectName("Muted")
        analysis_layout.addWidget(self.selection_status)
        root.addWidget(analysis_card, 3)

        hypothesis_card, hypothesis_layout = self._card("Формулирование и проверка гипотез")
        form = QFormLayout()
        self.hypothesis_feature = QComboBox()
        form.addRow("Фактор:", self.hypothesis_feature)
        self.hypothesis_method = QComboBox()
        self.hypothesis_method.addItem("Корреляция Пирсона", "pearson")
        self.hypothesis_method.addItem("Корреляция Спирмена", "spearman")
        form.addRow("Статистический критерий:", self.hypothesis_method)
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0.001, 0.20)
        self.alpha_spin.setDecimals(3)
        self.alpha_spin.setSingleStep(0.01)
        self.alpha_spin.setValue(0.05)
        form.addRow("Уровень значимости α:", self.alpha_spin)

        self.statement_edit = QPlainTextEdit()
        self.statement_edit.setPlaceholderText("Сформулируйте исследовательскую гипотезу…")
        self.statement_edit.setMaximumHeight(58)
        form.addRow("Исследовательская гипотеза:", self.statement_edit)
        self.h0_edit = QPlainTextEdit()
        self.h0_edit.setMaximumHeight(58)
        form.addRow("Нулевая гипотеза (H0):", self.h0_edit)
        self.h1_edit = QPlainTextEdit()
        self.h1_edit.setMaximumHeight(58)
        form.addRow("Альтернативная гипотеза (H1):", self.h1_edit)
        hypothesis_layout.addLayout(form)

        actions = QHBoxLayout()
        self.test_button = QPushButton("Проверить и сохранить гипотезу")
        self.test_button.setObjectName("PrimaryButton")
        self.test_button.clicked.connect(self._run_hypothesis_test)
        actions.addWidget(self.test_button)
        actions.addStretch(1)
        hypothesis_layout.addLayout(actions)

        self.hypothesis_result = QLabel("Выберите фактор, сформулируйте H0 и H1, затем запустите проверку.")
        self.hypothesis_result.setWordWrap(True)
        self.hypothesis_result.setObjectName("Muted")
        hypothesis_layout.addWidget(self.hypothesis_result)
        root.addWidget(hypothesis_card, 2)

        history_card, history_layout = self._card("Сохранённые результаты проверки гипотез")
        self.hypothesis_history = QTableView()
        self._configure_table(self.hypothesis_history)
        self.hypothesis_history.setMinimumHeight(120)
        history_layout.addWidget(self.hypothesis_history)
        root.addWidget(history_card, 1)

        self.hypothesis_feature.currentTextChanged.connect(self._update_hypothesis_templates)
        self.hypothesis_method.currentIndexChanged.connect(self._update_hypothesis_templates)

    def _refresh_all(self):
        self.version_label.setText(
            f"Текущая версия: {self.version_name} · ID версии: {self.version_id} · Целевая переменная: {self.target}"
        )
        try:
            candidates = numeric_factor_names(self.df, self.target)
        except (KeyError, ValueError) as exc:
            candidates = []
            self.analysis_summary.setText(str(exc))
        selected = set(self.service.load_factor_selection(self.task_id, self.version_id))
        saved_analysis = self.service.list_factor_analysis_results(self.task_id, self.version_id)
        self._analysis_rows = self._merge_saved_analysis(saved_analysis, candidates)
        self._populate_factor_table(candidates, selected)
        self._populate_hypothesis_features(candidates)
        self._refresh_hypothesis_history()
        non_numeric = [
            str(column) for column in self.df.columns
            if column != self.target and not pd.api.types.is_numeric_dtype(self.df[column].dtype)
        ]
        if candidates:
            note = f"Доступно числовых/закодированных факторов: {len(candidates)}."
        else:
            note = "Числовые факторы не найдены. Выполните кодирование категориальных признаков на вкладке «ИАД → Подготовка»."
        if non_numeric:
            preview = ", ".join(non_numeric[:8])
            suffix = " и другие" if len(non_numeric) > 8 else ""
            note += f" Не включены незакодированные признаки: {preview}{suffix}."
        note += " Для корреляций используются пары наблюдений без пропусков."
        self._base_analysis_note = note
        self.analysis_summary.setText(note)
        self._update_selection_status()

    @staticmethod
    def _merge_saved_analysis(saved: list[dict[str, Any]], candidates: list[str]) -> list[dict[str, Any]]:
        by_feature: dict[str, dict[str, Any]] = {name: {"feature": name} for name in candidates}
        for row in saved:
            feature = str(row["feature"])
            if feature not in by_feature:
                continue
            method = row["method"]
            if method == "pearson":
                by_feature[feature]["pearson_r"] = row["coefficient"]
                by_feature[feature]["pearson_p_value"] = row["p_value"]
            elif method == "spearman":
                by_feature[feature]["spearman_rho"] = row["coefficient"]
                by_feature[feature]["spearman_p_value"] = row["p_value"]
            metadata = row.get("metadata", {})
            if metadata:
                by_feature[feature]["recommendation"] = metadata.get("recommendation")
                by_feature[feature]["reason"] = metadata.get("reason")
                by_feature[feature]["sample_size"] = metadata.get("sample_size")
                by_feature[feature]["strength"] = metadata.get("strength")
        return list(by_feature.values())

    def _populate_factor_table(self, candidates: list[str], selected: set[str]):
        model = QStandardItemModel(self.factor_table)
        model.setHorizontalHeaderLabels([
            "В модель", "Фактор", "Тип", "Уникальные", "Пропуски",
            "Pearson r", "p-value", "Spearman ρ", "p-value", "Рекомендация", "Обоснование",
        ])
        analysis_by_feature = {row["feature"]: row for row in self._analysis_rows}
        for feature in candidates:
            series = self.df[feature]
            analysis = analysis_by_feature.get(feature, {})
            check_item = QStandardItem("")
            check_item.setCheckable(True)
            check_item.setCheckState(Qt.CheckState.Checked if feature in selected else Qt.CheckState.Unchecked)
            check_item.setEditable(False)
            check_item.setData(feature, Qt.ItemDataRole.UserRole)
            values = [
                feature,
                str(series.dtype),
                int(series.nunique(dropna=True)),
                int(series.isna().sum()),
                self._format(analysis.get("pearson_r")),
                self._format_p_value(analysis.get("pearson_p_value")),
                self._format(analysis.get("spearman_rho")),
                self._format_p_value(analysis.get("spearman_p_value")),
                analysis.get("recommendation", "Не рассчитана"),
                analysis.get("reason", ""),
            ]
            items = [check_item]
            for value in values:
                item = QStandardItem(str(value))
                item.setEditable(False)
                items.append(item)
            model.appendRow(items)
        self._building_model = True
        model.itemChanged.connect(self._selection_changed)
        self.factor_table.setModel(model)
        self.factor_table.resizeColumnsToContents()
        self._building_model = False

    def _populate_hypothesis_features(self, candidates: list[str]):
        current = self.hypothesis_feature.currentText()
        self.hypothesis_feature.blockSignals(True)
        self.hypothesis_feature.clear()
        self.hypothesis_feature.addItems(candidates)
        if current in candidates:
            self.hypothesis_feature.setCurrentText(current)
        else:
            selected = self._selected_features()
            if selected:
                self.hypothesis_feature.setCurrentText(selected[0])
        self.hypothesis_feature.blockSignals(False)
        self._update_hypothesis_templates()
        self.test_button.setEnabled(bool(candidates))

    def _selected_features(self) -> list[str]:
        result: list[str] = []
        model = self.factor_table.model()
        if model is None:
            return result
        for row in range(model.rowCount()):
            item = model.item(row, 0)
            if item and item.checkState() == Qt.CheckState.Checked:
                name = item.data(Qt.ItemDataRole.UserRole)
                if name:
                    result.append(str(name))
        return result

    def _selection_changed(self, *_):
        if self._building_model:
            return
        self._update_selection_status()

    def _update_selection_status(self):
        selected = self._selected_features()
        self.selection_status.setText(
            f"Выбрано факторов для будущей модели: {len(selected)}. Выбор сохраняется отдельно для каждой версии данных."
        )

    def _calculate_correlations(self):
        try:
            self._analysis_rows = analyze_factor_correlations(self.df, self.target)
            self.service.save_factor_analysis_results(
                self.task_id, self.version_id, self._analysis_rows
            )
            self._populate_factor_table(numeric_factor_names(self.df, self.target), set(self._selected_features()))
            self.analysis_summary.setText(
                f"Корреляции Пирсона и Спирмена рассчитаны и сохранены для {len(self._analysis_rows)} факторов. "
                "p-value приведены отдельно для каждого метода; слабая корреляция сама по себе не означает, что фактор бесполезен. "
                + getattr(self, "_base_analysis_note", "")
            )
            self._update_selection_status()
        except Exception as exc:
            QMessageBox.warning(self, "Корреляционный анализ", str(exc))

    def _save_selection(self):
        try:
            selected = self._selected_features()
            self.service.save_factor_selection(self.task_id, self.version_id, selected)
            self.selection_saved.emit(selected)
            QMessageBox.information(
                self, "Выбор факторов сохранён",
                f"Сохранено факторов: {len(selected)}. Выбор привязан к версии «{self.version_name}».",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить выбор", str(exc))

    def _update_hypothesis_templates(self, *_):
        feature = self.hypothesis_feature.currentText()
        if not feature:
            self.statement_edit.clear()
            self.h0_edit.clear()
            self.h1_edit.clear()
            return
        method = self.hypothesis_method.currentData()
        relation = "линейная корреляционная связь" if method == "pearson" else "монотонная связь"
        symbol = "r" if method == "pearson" else "ρ"
        self.statement_edit.setPlainText(
            f"Существует статистически значимая {relation} между фактором «{feature}» и целевой переменной «{self.target}»."
        )
        self.h0_edit.setPlainText(
            f"H0: статистически значимая {relation} между «{feature}» и «{self.target}» отсутствует ({symbol} = 0)."
        )
        self.h1_edit.setPlainText(
            f"H1: статистически значимая {relation} между «{feature}» и «{self.target}» существует ({symbol} ≠ 0)."
        )

    def _run_hypothesis_test(self):
        feature = self.hypothesis_feature.currentText()
        statement = self.statement_edit.toPlainText().strip()
        null_hypothesis = self.h0_edit.toPlainText().strip()
        alternative_hypothesis = self.h1_edit.toPlainText().strip()
        if not feature:
            QMessageBox.warning(self, "Проверка гипотезы", "Выберите числовой или закодированный фактор.")
            return
        if not statement or not null_hypothesis or not alternative_hypothesis:
            QMessageBox.warning(self, "Проверка гипотезы", "Заполните формулировку гипотезы, H0 и H1.")
            return
        try:
            result = test_correlation_hypothesis(
                self.df, feature, self.target,
                str(self.hypothesis_method.currentData()), self.alpha_spin.value(),
            )
            self.service.save_hypothesis_result(
                task_id=self.task_id,
                version_id=self.version_id,
                feature_name=feature,
                result=result,
                statement=statement,
                null_hypothesis=null_hypothesis,
                alternative_hypothesis=alternative_hypothesis,
            )
            self.hypothesis_result.setText(
                f"{result['decision']} · коэффициент = {result['coefficient']:.5f} · "
                f"p-value = {self._format_p_value(result['p_value'])} · α = {result['alpha']:.3f} · "
                f"n = {result['sample_size']}.\n{result['conclusion']}"
            )
            self._refresh_hypothesis_history()
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось проверить гипотезу", str(exc))

    def _refresh_hypothesis_history(self):
        rows = self.service.list_hypothesis_results(self.task_id, self.version_id)
        model = QStandardItemModel(self.hypothesis_history)
        model.setHorizontalHeaderLabels([
            "Фактор", "Метод", "Коэффициент", "p-value", "α", "n", "Решение", "Гипотеза",
        ])
        for row in rows:
            values = [
                row.get("feature", ""),
                "Пирсон" if row.get("test_method") == "pearson" else "Спирмен",
                self._format(row.get("coefficient")),
                self._format_p_value(row.get("p_value")),
                self._format(row.get("significance_level")),
                row.get("sample_size", "—"),
                row.get("decision", ""),
                row.get("statement", ""),
            ]
            items = []
            for value in values:
                item = QStandardItem(str(value))
                item.setEditable(False)
                items.append(item)
            model.appendRow(items)
        self.hypothesis_history.setModel(model)
        self.hypothesis_history.resizeColumnsToContents()

    @staticmethod
    def _format_p_value(value: Any) -> str:
        if value is None:
            return "—"
        try:
            number = float(value)
            if not pd.notna(number):
                return "—"
            if number == 0.0:
                return "< 1e-300"
            if number < 0.0001:
                return f"{number:.3e}"
            return f"{number:.5f}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _format(value: Any) -> str:
        if value is None:
            return "—"
        try:
            number = float(value)
            if not pd.notna(number):
                return "—"
            if abs(number) < 0.0001 and number != 0:
                return f"{number:.3e}"
            return f"{number:.5f}"
        except (TypeError, ValueError):
            return str(value)

    def set_context(self, dataframe: pd.DataFrame, version_id: int, version_name: str):
        """Обновляет данные после перехода на другую версию во вкладке ИАД."""
        self.df = dataframe.copy(deep=True)
        self.version_id = int(version_id)
        self.version_name = str(version_name)
        self._analysis_rows = []
        self.hypothesis_result.setText("Выберите фактор и сформулируйте гипотезу для новой версии данных.")
        self._refresh_all()
