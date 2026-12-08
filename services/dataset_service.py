from __future__ import annotations

import json
import math
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from database.db import Database


@dataclass
class ProcessedVersionResult:
    version_id: int
    version_name: str
    file_path: str
    dataframe: pd.DataFrame
    row_count: int
    missing_count: int
    duplicate_count: int


@dataclass
class DatasetImportResult:
    dataset_id: int
    version_id: int
    dataframe: pd.DataFrame
    source_path: str
    original_filename: str
    row_count: int
    column_count: int
    numeric_count: int
    categorical_count: int
    missing_count: int
    duplicate_count: int
    feature_rows: list[dict[str, Any]]
    stats_rows: list[dict[str, Any]]


def _python_value(value: Any):
    if value is None:
        return None
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


def _semantic_type(series: pd.Series) -> str:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "Логический"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "Дата и время"
    if pd.api.types.is_numeric_dtype(dtype):
        unique = series.dropna().nunique()
        if unique <= 2:
            return "Бинарный числовой"
        return "Числовой"
    return "Категориальный"


def read_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_error = None
        for encoding in ("utf-8-sig", "cp1251", "latin1"):
            try:
                return pd.read_csv(path, encoding=encoding, sep=None, engine="python")
            except Exception as exc:
                last_error = exc
        raise ValueError(f"Не удалось прочитать CSV. Последняя ошибка: {last_error}")
    if suffix == ".xlsx":
        return pd.read_excel(path)
    raise ValueError("Поддерживаются только файлы CSV и XLSX.")


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        raise ValueError("Файл не содержит строк данных.")
    if len(df.columns) == 0:
        raise ValueError("В файле не найдены столбцы.")
    if len(df.columns) > 100:
        raise ValueError(f"В датасете {len(df.columns)} столбцов. Максимально поддерживается 100.")
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError("Названия столбцов должны быть уникальными. Повторяются: " + ", ".join(map(str, duplicates)))

    numeric_columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c].dtype)
                       and not pd.api.types.is_bool_dtype(df[c].dtype)]
    categorical_columns = [c for c in df.columns if c not in numeric_columns]
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_count": len(numeric_columns),
        "categorical_count": len(categorical_columns),
        "missing_count": int(df.isna().sum().sum()),
        "duplicate_count": int(df.duplicated().sum()),
    }


def _column_statistics(series: pd.Series) -> dict[str, Any]:
    result: dict[str, Any] = {
        "missing_count": int(series.isna().sum()),
        "unique_count": int(series.nunique(dropna=True)),
        "minimum": None,
        "maximum": None,
        "mean": None,
        "median": None,
        "std_dev": None,
        "outlier_count": 0,
    }
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        clean = pd.to_numeric(series, errors="coerce").dropna()
        if not clean.empty:
            result.update({
                "minimum": float(clean.min()),
                "maximum": float(clean.max()),
                "mean": float(clean.mean()),
                "median": float(clean.median()),
                "std_dev": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
            })
    return result


class DatasetService:
    def __init__(self, database: Database, project_root: str | Path):
        self.database = database
        self.project_root = Path(project_root)
        self.upload_dir = self.project_root / "data" / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def import_file(self, source: str | Path, name: str | None = None,
                    description: str = "", topic: str = "") -> DatasetImportResult:
        source = Path(source).resolve()
        df = read_dataset(source)
        info = inspect_dataframe(df)
        safe_name = source.name
        destination = self.upload_dir / safe_name
        if source != destination.resolve():
            if destination.exists():
                destination = self.upload_dir / f"{source.stem}_{abs(hash(str(source))) % 100000:05d}{source.suffix}"
            shutil.copy2(source, destination)

        dataset_name = (name or source.stem).strip() or source.stem
        feature_rows: list[dict[str, Any]] = []
        stats_rows: list[dict[str, Any]] = []
        for position, column in enumerate(df.columns, start=1):
            series = df[column]
            feature_rows.append({
                "position": position,
                "source_column": str(column),
                "display_name": str(column),
                "data_type": str(series.dtype),
                "semantic_type": _semantic_type(series),
                "description": None,
            })
            stats_rows.append({"position": position, **_column_statistics(series)})

        try:
            with self.database.connect() as connection:
                cursor = connection.execute(
                    "INSERT INTO Dataset(name, description, topic, source_filename, source_path) VALUES (?, ?, ?, ?, ?)",
                    (dataset_name, description, topic, source.name, str(destination)),
                )
                dataset_id = int(cursor.lastrowid)
                cursor = connection.execute(
                    """INSERT INTO DataVersion(dataset_id, version_type, name, file_path, row_count,
                       feature_count, numeric_feature_count, categorical_feature_count, duplicate_count)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (dataset_id, "Исходная", "Исходная версия", str(destination), info["row_count"],
                     info["column_count"], info["numeric_count"], info["categorical_count"], info["duplicate_count"]),
                )
                version_id = int(cursor.lastrowid)

                feature_ids = []
                for feature in feature_rows:
                    cursor = connection.execute(
                        """INSERT INTO Feature(dataset_id, position, source_column, display_name,
                           data_type, semantic_type, description) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (dataset_id, feature["position"], feature["source_column"], feature["display_name"],
                         feature["data_type"], feature["semantic_type"], feature["description"]),
                    )
                    feature_ids.append(int(cursor.lastrowid))

                for feature_id, stats in zip(feature_ids, stats_rows):
                    connection.execute(
                        """INSERT INTO FeatureStats(version_id, feature_id, missing_count, unique_count,
                           minimum, maximum, mean, median, std_dev, outlier_count)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (version_id, feature_id, stats["missing_count"], stats["unique_count"],
                         stats["minimum"], stats["maximum"], stats["mean"], stats["median"],
                         stats["std_dev"], stats["outlier_count"]),
                    )

                columns = [f"factor_{i}" for i in range(1, 101)]
                insert_sql = ("INSERT INTO Observation(version_id, " + ", ".join(columns) + ") VALUES (" +
                              ", ".join(["?"] * 101) + ")")
                batch = []
                for row in df.itertuples(index=False, name=None):
                    values = [_python_value(value) for value in row]
                    values.extend([None] * (100 - len(values)))
                    batch.append((version_id, *values))
                    if len(batch) >= 1000:
                        connection.executemany(insert_sql, batch)
                        batch.clear()
                if batch:
                    connection.executemany(insert_sql, batch)
        except Exception:
            # Не оставляем копию файла, если транзакция импорта завершилась ошибкой.
            if destination.exists() and destination.resolve() != source:
                try:
                    destination.unlink()
                except OSError:
                    pass
            raise

        return DatasetImportResult(
            dataset_id=dataset_id, version_id=version_id, dataframe=df,
            source_path=str(destination), original_filename=source.name,
            row_count=info["row_count"], column_count=info["column_count"],
            numeric_count=info["numeric_count"], categorical_count=info["categorical_count"],
            missing_count=info["missing_count"], duplicate_count=info["duplicate_count"],
            feature_rows=feature_rows, stats_rows=stats_rows,
        )

    def update_metadata(self, dataset_id: int, name: str, description: str, topic: str) -> None:
        with self.database.connect() as connection:
            connection.execute(
                "UPDATE Dataset SET name=?, description=?, topic=? WHERE dataset_id=?",
                (name.strip(), description.strip(), topic.strip(), dataset_id),
            )

    def create_or_get_task(self, dataset_id: int, target_feature_id: int,
                           dataset_name: str, target_name: str) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT task_id FROM Task WHERE dataset_id=? AND target_feature_id=? ORDER BY task_id DESC LIMIT 1",
                (dataset_id, target_feature_id),
            ).fetchone()
            if row:
                return int(row["task_id"])
            cursor = connection.execute(
                """INSERT INTO Task(dataset_id, target_feature_id, name, problem_statement, executor, prediction_moment)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (dataset_id, target_feature_id, f"Регрессия: {target_name}",
                 f"Прогнозирование признака «{target_name}» по выбранным факторам датасета «{dataset_name}».",
                 "", ""),
            )
            return int(cursor.lastrowid)

    def save_eda_result(
        self,
        task_id: int,
        version_id: int,
        analysis_type: str,
        method_parameters: dict[str, Any] | str | None = None,
        feature_id: int | None = None,
        target_feature_id: int | None = None,
        chart_type: str | None = None,
        result_path: str | None = None,
        conclusion: str | None = None,
    ) -> int:
        """Сохраняет результат исследовательского анализа в EDAResult."""
        if isinstance(method_parameters, dict):
            parameters_text = json.dumps(method_parameters, ensure_ascii=False, default=str)
        else:
            parameters_text = method_parameters
        with self.database.connect() as connection:
            cursor = connection.execute(
                """INSERT INTO EDAResult(
                    task_id, version_id, feature_id, target_feature_id, analysis_type,
                    chart_type, method_parameters, result_path, conclusion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (task_id, version_id, feature_id, target_feature_id, analysis_type,
                 chart_type, parameters_text, result_path, conclusion),
            )
            return int(cursor.lastrowid)

    def save_factor_selection(
        self,
        task_id: int,
        version_id: int,
        selected_features: list[str],
    ) -> int:
        """Сохраняет ручной выбор факторов в EDAResult для конкретной версии."""
        selected = list(dict.fromkeys(str(name) for name in selected_features))
        with self.database.connect() as connection:
            task = connection.execute(
                "SELECT dataset_id, target_feature_id FROM Task WHERE task_id=?", (task_id,)
            ).fetchone()
            version = connection.execute(
                "SELECT dataset_id FROM DataVersion WHERE version_id=?", (version_id,)
            ).fetchone()
            if task is None or version is None or int(task["dataset_id"]) != int(version["dataset_id"]):
                raise ValueError("Задача и версия данных не найдены или относятся к разным датасетам.")
            target_row = connection.execute(
                "SELECT source_column FROM Feature WHERE feature_id=?", (int(task["target_feature_id"]),)
            ).fetchone()
            active_rows = connection.execute(
                """SELECT f.source_column FROM Feature f
                JOIN FeatureStats fs ON fs.feature_id=f.feature_id
                WHERE f.dataset_id=? AND fs.version_id=?""",
                (int(task["dataset_id"]), version_id),
            ).fetchall()
            active_names = {str(row["source_column"]) for row in active_rows}
            if target_row is None:
                raise ValueError("Не найдена целевая переменная задачи.")
            target_name = str(target_row["source_column"])
            invalid = [name for name in selected if name not in active_names or name == target_name]
            if invalid:
                raise ValueError("Выбраны недоступные факторы или сама целевая переменная: " + ", ".join(invalid))
            cursor = connection.execute(
                """INSERT INTO EDAResult(
                    task_id, version_id, feature_id, target_feature_id, analysis_type,
                    chart_type, method_parameters, result_path, conclusion
                ) VALUES (?, ?, NULL, ?, ?, NULL, ?, NULL, ?)""",
                (
                    task_id, version_id, int(task["target_feature_id"]), "Ручной выбор факторов",
                    json.dumps({"selected_features": selected}, ensure_ascii=False),
                    f"Пользователь вручную выбрал факторов: {len(selected)}.",
                ),
            )
            return int(cursor.lastrowid)

    def load_factor_selection(self, task_id: int, version_id: int) -> list[str]:
        """Загружает последний сохранённый ручной выбор для указанной версии."""
        row = self.database.fetchone(
            """SELECT method_parameters FROM EDAResult
            WHERE task_id=? AND version_id=? AND analysis_type='Ручной выбор факторов'
            ORDER BY eda_result_id DESC LIMIT 1""",
            (task_id, version_id),
        )
        if row is None:
            return []
        try:
            payload = json.loads(row["method_parameters"] or "{}")
        except (TypeError, json.JSONDecodeError):
            return []
        selected = payload.get("selected_features", []) if isinstance(payload, dict) else []
        return [str(name) for name in selected] if isinstance(selected, list) else []

    def save_factor_analysis_results(
        self,
        task_id: int,
        version_id: int,
        analysis_rows: list[dict[str, Any]],
        target_threshold: float = 0.30,
    ) -> int:
        """Сохраняет рассчитанные Pearson/Spearman в FactorAnalysis и EDAResult."""
        with self.database.connect() as connection:
            task = connection.execute(
                "SELECT dataset_id, target_feature_id FROM Task WHERE task_id=?", (task_id,)
            ).fetchone()
            version = connection.execute(
                "SELECT dataset_id FROM DataVersion WHERE version_id=?", (version_id,)
            ).fetchone()
            if task is None or version is None or int(task["dataset_id"]) != int(version["dataset_id"]):
                raise ValueError("Задача и версия данных не найдены или относятся к разным датасетам.")
            active_rows = connection.execute(
                """SELECT f.feature_id, f.source_column FROM Feature f
                JOIN FeatureStats fs ON fs.feature_id=f.feature_id
                WHERE f.dataset_id=? AND fs.version_id=?""",
                (int(task["dataset_id"]), version_id),
            ).fetchall()
            active_ids = {str(row["source_column"]): int(row["feature_id"]) for row in active_rows}
            target_row = connection.execute(
                "SELECT source_column FROM Feature WHERE feature_id=?", (int(task["target_feature_id"]),)
            ).fetchone()
            target_name = str(target_row["source_column"]) if target_row else ""
            if not target_name:
                raise ValueError("Не найдена целевая переменная задачи.")

            saved_count = 0
            for result in analysis_rows:
                feature_name = str(result.get("feature", ""))
                feature_id = active_ids.get(feature_name)
                if feature_id is None or feature_name == target_name:
                    continue
                for method, coefficient_key, p_value_key in (
                    ("pearson", "pearson_r", "pearson_p_value"),
                    ("spearman", "spearman_rho", "spearman_p_value"),
                ):
                    coefficient = result.get(coefficient_key)
                    p_value = result.get(p_value_key)
                    if coefficient is None or p_value is None:
                        continue
                    coefficient = float(coefficient)
                    p_value = float(p_value)
                    recommendation = abs(coefficient) >= float(target_threshold)
                    metadata = {
                        "version_id": int(version_id),
                        "target": target_name,
                        "sample_size": int(result.get("sample_size", 0)),
                        "strength": result.get("strength"),
                        "recommendation": result.get("recommendation"),
                        "reason": result.get("reason"),
                    }
                    connection.execute(
                        """INSERT INTO FactorAnalysis(
                            task_id, feature_id, dependency_type, association_strength,
                            p_value, significance_level, recommended, conclusion
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            task_id, feature_id, method, coefficient, p_value, 0.05,
                            int(recommendation), json.dumps(metadata, ensure_ascii=False),
                        ),
                    )
                    saved_count += 1

            payload = {
                "target": target_name,
                "target_threshold": float(target_threshold),
                "rows": analysis_rows,
            }
            cursor = connection.execute(
                """INSERT INTO EDAResult(
                    task_id, version_id, feature_id, target_feature_id, analysis_type,
                    chart_type, method_parameters, result_path, conclusion
                ) VALUES (?, ?, NULL, ?, ?, NULL, ?, NULL, ?)""",
                (
                    task_id, version_id, int(task["target_feature_id"]), "Анализ факторов и корреляций",
                    json.dumps(payload, ensure_ascii=False, default=str),
                    f"Рассчитаны корреляции для {len(analysis_rows)} числовых факторов.",
                ),
            )
            return int(cursor.lastrowid)

    def list_factor_analysis_results(self, task_id: int, version_id: int) -> list[dict[str, Any]]:
        """Возвращает последние сохранённые результаты корреляционного анализа текущей версии."""
        rows = self.database.fetchall(
            """SELECT fa.factor_analysis_id, fa.feature_id, fa.dependency_type,
                      fa.association_strength, fa.p_value, fa.significance_level,
                      fa.recommended, fa.conclusion, f.source_column
            FROM FactorAnalysis fa JOIN Feature f ON f.feature_id=fa.feature_id
            WHERE fa.task_id=? ORDER BY fa.factor_analysis_id DESC""",
            (task_id,),
        )
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            try:
                metadata = json.loads(row["conclusion"] or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(metadata, dict) or int(metadata.get("version_id", -1)) != int(version_id):
                continue
            key = (str(row["source_column"]), str(row["dependency_type"]))
            if key not in latest:
                latest[key] = {
                    "feature": key[0],
                    "method": key[1],
                    "coefficient": row["association_strength"],
                    "p_value": row["p_value"],
                    "significance_level": row["significance_level"],
                    "recommended": bool(row["recommended"]) if row["recommended"] is not None else False,
                    "metadata": metadata,
                }
        return list(latest.values())

    def save_hypothesis_result(
        self,
        task_id: int,
        version_id: int,
        feature_name: str,
        result: dict[str, Any],
        statement: str,
        null_hypothesis: str,
        alternative_hypothesis: str,
    ) -> tuple[int, int]:
        """Сохраняет анализ фактора и пользовательскую гипотезу в двух утверждённых сущностях."""
        with self.database.connect() as connection:
            task = connection.execute(
                "SELECT dataset_id, target_feature_id FROM Task WHERE task_id=?", (task_id,)
            ).fetchone()
            version = connection.execute(
                "SELECT dataset_id FROM DataVersion WHERE version_id=?", (version_id,)
            ).fetchone()
            if task is None or version is None or int(task["dataset_id"]) != int(version["dataset_id"]):
                raise ValueError("Задача и версия данных не найдены или относятся к разным датасетам.")
            feature = connection.execute(
                """SELECT f.feature_id FROM Feature f
                JOIN FeatureStats fs ON fs.feature_id=f.feature_id
                WHERE f.dataset_id=? AND f.source_column=? AND fs.version_id=?""",
                (int(task["dataset_id"]), feature_name, version_id),
            ).fetchone()
            if feature is None:
                raise ValueError("Выбранный фактор отсутствует в текущей версии данных.")
            metadata = {
                "version_id": int(version_id),
                "sample_size": int(result["sample_size"]),
                "coefficient": float(result["coefficient"]),
                "method": str(result["method"]),
                "target": str(result["target"]),
            }
            cursor = connection.execute(
                """INSERT INTO FactorAnalysis(
                    task_id, feature_id, dependency_type, association_strength,
                    p_value, significance_level, recommended, conclusion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    task_id, int(feature["feature_id"]), str(result["method"]),
                    float(result["coefficient"]), float(result["p_value"]),
                    float(result["alpha"]), int(abs(float(result["coefficient"])) >= 0.30),
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
            factor_analysis_id = int(cursor.lastrowid)
            recommendation = abs(float(result["coefficient"])) >= 0.30
            hypothesis_metadata = {
                **metadata,
                "recommendation": "Кандидат для рассмотрения" if recommendation else "Низкий приоритет по корреляции",
                "reason": "Рекомендация основана на модуле коэффициента корреляции; окончательный выбор остаётся за пользователем.",
                "strength": None,
                "conclusion": str(result["conclusion"]),
            }
            cursor = connection.execute(
                """INSERT INTO Hypothesis(
                    factor_analysis_id, hypothesis_type, statement, test_method,
                    null_hypothesis, alternative_hypothesis, test_statistic,
                    p_value, significance_level, decision, conclusion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    factor_analysis_id, "Связь фактора с целевой переменной", statement.strip(),
                    str(result["method"]), null_hypothesis.strip(), alternative_hypothesis.strip(),
                    float(result["test_statistic"]), float(result["p_value"]),
                    float(result["alpha"]), str(result["decision"]),
                    json.dumps(hypothesis_metadata, ensure_ascii=False),
                ),
            )
            hypothesis_id = int(cursor.lastrowid)
            connection.execute(
                """INSERT INTO EDAResult(
                    task_id, version_id, feature_id, target_feature_id, analysis_type,
                    chart_type, method_parameters, result_path, conclusion
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, ?)""",
                (
                    task_id, version_id, int(feature["feature_id"]), int(task["target_feature_id"]),
                    "Проверка корреляционной гипотезы",
                    json.dumps({
                        "hypothesis_id": hypothesis_id,
                        "statement": statement,
                        "null_hypothesis": null_hypothesis,
                        "alternative_hypothesis": alternative_hypothesis,
                        **result,
                    }, ensure_ascii=False),
                    str(result["conclusion"]),
                ),
            )
            return factor_analysis_id, hypothesis_id

    def list_hypothesis_results(self, task_id: int, version_id: int) -> list[dict[str, Any]]:
        """Возвращает сохранённые гипотезы для текущей версии, сохраняя историю в SQLite."""
        rows = self.database.fetchall(
            """SELECT h.hypothesis_id, h.statement, h.test_method, h.null_hypothesis,
                      h.alternative_hypothesis, h.test_statistic, h.p_value,
                      h.significance_level, h.decision, h.conclusion,
                      f.source_column AS feature
            FROM Hypothesis h
            JOIN FactorAnalysis fa ON fa.factor_analysis_id=h.factor_analysis_id
            JOIN Feature f ON f.feature_id=fa.feature_id
            WHERE fa.task_id=? ORDER BY h.hypothesis_id DESC""",
            (task_id,),
        )
        result = []
        for row in rows:
            item = dict(row)
            try:
                metadata = json.loads(item.get("conclusion") or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(metadata, dict) or int(metadata.get("version_id", -1)) != int(version_id):
                continue
            item["sample_size"] = metadata.get("sample_size")
            item["coefficient"] = metadata.get("coefficient")
            item["target"] = metadata.get("target")
            item["conclusion_text"] = metadata.get("conclusion", "")
            result.append(item)
        return result

    def list_versions(self, task_id: int) -> list[dict[str, Any]]:
        """Возвращает историю фактически созданных версий, не смешивая её с отложенными планами."""
        rows = self.database.fetchall(
            """SELECT
                dv.version_id, dv.name, dv.version_type, dv.row_count, dv.feature_count,
                dv.duplicate_count,
                COALESCE((SELECT SUM(fs.missing_count) FROM FeatureStats fs
                          WHERE fs.version_id=dv.version_id), 0) AS missing_count,
                ps.operation_type, ps.method, ps.result
            FROM DataVersion dv
            JOIN Task t ON t.dataset_id=dv.dataset_id
            LEFT JOIN PrepPipeline pp
                ON pp.output_version_id=dv.version_id
                AND pp.input_version_id<>pp.output_version_id
            LEFT JOIN PrepStep ps ON ps.pipeline_id=pp.pipeline_id
            WHERE t.task_id=?
            ORDER BY dv.version_id""",
            (task_id,),
        )
        return [dict(row) for row in rows]

    def list_feature_ids(self, task_id: int, version_id: int | None = None) -> dict[str, int]:
        """Возвращает признаки датасета; при version_id ограничивает только активными признаками версии."""
        if version_id is None:
            rows = self.database.fetchall(
                """SELECT f.source_column, f.feature_id
                FROM Feature f JOIN Task t ON t.dataset_id=f.dataset_id
                WHERE t.task_id=? ORDER BY f.position""",
                (task_id,),
            )
        else:
            rows = self.database.fetchall(
                """SELECT f.source_column, f.feature_id
                FROM Feature f JOIN FeatureStats fs ON fs.feature_id=f.feature_id
                JOIN Task t ON t.dataset_id=f.dataset_id
                WHERE t.task_id=? AND fs.version_id=? ORDER BY f.position""",
                (task_id, version_id),
            )
        return {str(row["source_column"]): int(row["feature_id"]) for row in rows}

    def save_preprocessing_plan(
        self,
        task_id: int,
        version_id: int,
        method: str,
        columns: list[str],
        parameters: dict[str, Any] | None = None,
    ) -> int:
        """Сохраняет отложенный план обработки, который будет обучен после разбиения данных."""
        allowed_methods = {"StandardScaler", "RobustScaler", "MinMaxScaler", "TargetEncoder"}
        if method not in allowed_methods:
            raise ValueError("Неизвестный метод предварительной обработки.")
        if not columns:
            raise ValueError("Не выбраны признаки для обработки.")
        if method == "TargetEncoder" and len(columns) != 1:
            raise ValueError("Target Encoding применяется к одному категориальному признаку за раз.")
        parameters = dict(parameters or {})
        parameters.update({"columns": list(columns)})
        parameters["fit_scope"] = "train_only_oof" if method == "TargetEncoder" else "train_only"
        with self.database.connect() as connection:
            task = connection.execute(
                "SELECT dataset_id FROM Task WHERE task_id=?", (task_id,)
            ).fetchone()
            version = connection.execute(
                "SELECT dataset_id FROM DataVersion WHERE version_id=?", (version_id,)
            ).fetchone()
            if task is None or version is None:
                raise ValueError("Не найдена задача или версия данных.")
            if int(task["dataset_id"]) != int(version["dataset_id"]):
                raise ValueError("Задача и версия данных относятся к разным датасетам.")
            feature_metadata = {
                str(row["source_column"]): str(row["semantic_type"])
                for row in connection.execute(
                    """SELECT f.source_column, f.semantic_type FROM Feature f
                    JOIN FeatureStats fs ON fs.feature_id=f.feature_id
                    WHERE fs.version_id=?""",
                    (version_id,),
                ).fetchall()
            }
            unknown = [column for column in columns if column not in feature_metadata]
            if unknown:
                raise ValueError("В выбранной версии отсутствуют признаки: " + ", ".join(unknown))
            if method == "TargetEncoder":
                categorical = [column for column in columns if feature_metadata[column] not in {"Категориальный", "Логический"}]
                if categorical:
                    raise ValueError("Target Encoding доступен только для категориальных факторов: " + ", ".join(categorical))
                target_row = connection.execute(
                    "SELECT f.source_column, f.semantic_type FROM Task t JOIN Feature f ON f.feature_id=t.target_feature_id WHERE t.task_id=?",
                    (task_id,),
                ).fetchone()
                if target_row is None:
                    raise ValueError("Не найдена целевая переменная задачи.")
                target_column = str(target_row["source_column"])
                if target_column in columns:
                    raise ValueError("Целевую переменную нельзя кодировать как фактор.")
                if target_column not in feature_metadata:
                    raise ValueError("Целевая переменная отсутствует в выбранной версии данных.")
                if target_row["semantic_type"] not in {"Числовой", "Бинарный числовой"}:
                    raise ValueError("Для Target Encoding в задаче регрессии нужна числовая целевая переменная.")
                if parameters.get("target_column") != target_column:
                    raise ValueError("Параметр целевой переменной не совпадает с задачей регрессии.")
            else:
                non_numeric = [
                    column for column in columns
                    if feature_metadata[column] not in {"Числовой", "Бинарный числовой"}
                ]
                if non_numeric:
                    raise ValueError("Масштабирование доступно только для числовых факторов: " + ", ".join(non_numeric))
            cursor = connection.execute(
                """INSERT INTO PrepPipeline(
                    task_id, input_version_id, output_version_id, name, description
                ) VALUES (?, ?, ?, ?, ?)""",
                (task_id, version_id, version_id,
                 f"План предварительной обработки: {method}",
                 ("Target Encoder будет обучен только на обучающей выборке; для train применяется out-of-fold кодирование."
                  if method == "TargetEncoder" else
                  "Отложенное применение: параметры преобразования будут обучены только на обучающей выборке после разбиения данных.")),
            )
            pipeline_id = int(cursor.lastrowid)
            cursor = connection.execute(
                """INSERT INTO PrepStep(
                    pipeline_id, step_number, operation_type, feature_id, method,
                    method_parameters, applied, result
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (pipeline_id, 1,
                 "Target Encoding (отложенное применение)" if method == "TargetEncoder" else "Масштабирование (отложенное применение)",
                 None, method, json.dumps(parameters, ensure_ascii=False, default=str), 0,
                 ("Ожидает разбиения данных. Для обучающей выборки будет выполнено OOF-кодирование; validation/test используют mapping обучающей выборки."
                  if method == "TargetEncoder" else
                  "Ожидает разбиения данных. Fit будет выполнен только на обучающей выборке.")),
            )
            return int(cursor.lastrowid)

    def list_preprocessing_plans(self, task_id: int, version_id: int) -> list[dict[str, Any]]:
        """Возвращает отложенные планы обработки для конкретной версии данных."""
        rows = self.database.fetchall(
            """SELECT ps.step_id, ps.operation_type, ps.method, ps.method_parameters,
                      ps.applied, ps.result
            FROM PrepPipeline pp JOIN PrepStep ps ON ps.pipeline_id=pp.pipeline_id
            WHERE pp.task_id=? AND pp.input_version_id=? AND pp.output_version_id=?
            ORDER BY pp.pipeline_id, ps.step_number""",
            (task_id, version_id, version_id),
        )
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["parameters"] = json.loads(item.pop("method_parameters") or "{}")
            except (TypeError, json.JSONDecodeError):
                item["parameters"] = {}
            result.append(item)
        return result

    def list_pending_preprocessing_steps(self, task_id: int, version_id: int) -> list[dict[str, Any]]:
        """Возвращает неисполненные шаги, которые модель должна применить после split."""
        rows = self.database.fetchall(
            """SELECT ps.step_id, ps.operation_type, ps.method, ps.method_parameters
            FROM PrepPipeline pp JOIN PrepStep ps ON ps.pipeline_id=pp.pipeline_id
            WHERE pp.task_id=? AND pp.input_version_id=?
              AND pp.output_version_id=pp.input_version_id AND ps.applied=0
            ORDER BY pp.pipeline_id, ps.step_number""",
            (task_id, version_id),
        )
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["parameters"] = json.loads(item.pop("method_parameters") or "{}")
            except (TypeError, json.JSONDecodeError):
                item["parameters"] = {}
            result.append(item)
        return result

    def mark_preprocessing_steps_applied(self, step_ids: list[int]) -> None:
        """Помечает отложенные шаги исполненными после успешного обучения модели."""
        if not step_ids:
            return
        placeholders = ",".join("?" for _ in step_ids)
        with self.database.connect() as connection:
            connection.execute(
                f"UPDATE PrepStep SET applied=1 WHERE step_id IN ({placeholders})",
                tuple(int(step_id) for step_id in step_ids),
            )

    def load_version_dataframe(self, task_id: int, version_id: int) -> tuple[pd.DataFrame, str]:
        """Открывает сохранённую версию, не меняя её и не создавая новую запись."""
        row = self.database.fetchone(
            """SELECT dv.dataset_id, dv.name, dv.file_path
            FROM DataVersion dv
            JOIN Task t ON t.dataset_id=dv.dataset_id
            WHERE t.task_id=? AND dv.version_id=?""",
            (task_id, version_id),
        )
        if row is None:
            raise ValueError("Выбранная версия не относится к текущей задаче.")
        path = Path(row["file_path"])
        if not path.exists():
            raise FileNotFoundError(f"Файл версии не найден: {path}")
        suffix = path.suffix.lower()
        if suffix == ".pkl":
            dataframe = pd.read_pickle(path)
        elif suffix in {".csv", ".xlsx"}:
            dataframe = read_dataset(path)
        else:
            raise ValueError(f"Неизвестный формат сохранённой версии: {suffix}")
        inspect_dataframe(dataframe)
        return dataframe, str(row["name"])

    def save_processed_version(
        self,
        task_id: int,
        input_version_id: int,
        dataframe: pd.DataFrame,
        operation_type: str,
        feature_id: int | None,
        method: str,
        parameters: dict[str, Any] | None = None,
        result_text: str = "",
    ) -> ProcessedVersionResult:
        """Создаёт новую версию; признаки можно заменять, удалять из версии и добавлять до лимита 100."""
        info = inspect_dataframe(dataframe)
        parameters = parameters or {}
        actual_columns = [str(column) for column in dataframe.columns]
        if len(actual_columns) != len(set(actual_columns)):
            raise ValueError("Названия признаков должны быть уникальными.")

        with self.database.connect() as connection:
            task = connection.execute("SELECT dataset_id FROM Task WHERE task_id=?", (task_id,)).fetchone()
            input_version = connection.execute("SELECT dataset_id FROM DataVersion WHERE version_id=?", (input_version_id,)).fetchone()
            if task is None or input_version is None:
                raise ValueError("Не найдена задача или входная версия данных.")
            dataset_id = int(task["dataset_id"])
            if int(input_version["dataset_id"]) != dataset_id:
                raise ValueError("Задача и входная версия относятся к разным датасетам.")

            input_feature_rows = connection.execute(
                """SELECT f.feature_id, f.position, f.source_column
                FROM Feature f JOIN FeatureStats fs ON fs.feature_id=f.feature_id
                WHERE fs.version_id=? ORDER BY f.position""",
                (input_version_id,),
            ).fetchall()
            expected_columns = [str(row["source_column"]) for row in input_feature_rows]
            existing_names = set(expected_columns)
            retained_columns = [name for name in actual_columns if name in existing_names]
            expected_retained = [name for name in expected_columns if name in set(actual_columns)]
            new_columns = [name for name in actual_columns if name not in existing_names]
            if retained_columns != expected_retained or actual_columns != retained_columns + new_columns:
                raise ValueError(
                    "Существующие признаки можно удалять из новой версии, но нельзя переставлять местами. "
                    "Новые признаки должны располагаться после сохранённых признаков."
                )
            if not actual_columns:
                raise ValueError("В версии должен остаться хотя бы один признак.")

            feature_rows = connection.execute(
                "SELECT feature_id, position, source_column FROM Feature WHERE dataset_id=? ORDER BY position",
                (dataset_id,),
            ).fetchall()
            feature_by_name = {str(row["source_column"]): int(row["feature_id"]) for row in feature_rows}
            position_by_name = {str(row["source_column"]): int(row["position"]) for row in feature_rows}
            next_position = max(position_by_name.values(), default=0) + 1
            unregistered_new_columns = [name for name in new_columns if name not in feature_by_name]
            if next_position + len(unregistered_new_columns) - 1 > 100:
                raise ValueError(
                    "Невозможно зарегистрировать новые признаки: информационная модель допускает "
                    "не более 100 уникальных позиций признаков для датасета."
                )
            if feature_id is not None and int(feature_id) not in set(feature_by_name.values()):
                raise ValueError("Выбранный признак не принадлежит датасету.")
            version_number = int(connection.execute(
                "SELECT COUNT(*) FROM DataVersion WHERE dataset_id=?", (dataset_id,)
            ).fetchone()[0]) + 1

        version_name = f"Версия {version_number} — {method}"
        artifact_dir = self.project_root / "artifacts" / "processed_data"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        file_path = artifact_dir / f"dataset_{dataset_id}_version_{version_number}_{uuid.uuid4().hex[:8]}.pkl"
        try:
            dataframe.to_pickle(file_path)
            stats_rows = [_column_statistics(dataframe[column]) for column in dataframe.columns]
            with self.database.connect() as connection:
                cursor = connection.execute(
                    """INSERT INTO DataVersion(
                        dataset_id, version_type, name, file_path, row_count, feature_count,
                        numeric_feature_count, categorical_feature_count, duplicate_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (dataset_id, "Обработанная", version_name, str(file_path), info["row_count"],
                     info["column_count"], info["numeric_count"], info["categorical_count"], info["duplicate_count"]),
                )
                output_version_id = int(cursor.lastrowid)

                for name in unregistered_new_columns:
                    series = dataframe[name]
                    cursor = connection.execute(
                        """INSERT INTO Feature(
                            dataset_id, position, source_column, display_name, data_type, semantic_type, description
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (dataset_id, next_position, name, name, str(series.dtype), _semantic_type(series),
                         "Создан при подготовке данных."),
                    )
                    feature_by_name[name] = int(cursor.lastrowid)
                    position_by_name[name] = next_position
                    next_position += 1

                for column, stats in zip(dataframe.columns, stats_rows):
                    column_name = str(column)
                    connection.execute(
                        """INSERT INTO FeatureStats(
                            version_id, feature_id, missing_count, unique_count, minimum,
                            maximum, mean, median, std_dev, outlier_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (output_version_id, feature_by_name[column_name], stats["missing_count"],
                         stats["unique_count"], stats["minimum"], stats["maximum"], stats["mean"],
                         stats["median"], stats["std_dev"], 0),
                    )

                factor_columns = [f"factor_{index}" for index in range(1, 101)]
                insert_sql = (
                    "INSERT INTO Observation(version_id, " + ", ".join(factor_columns) + ") VALUES ("
                    + ", ".join(["?"] * 101) + ")"
                )
                batch: list[tuple[Any, ...]] = []
                for row in dataframe.itertuples(index=False, name=None):
                    values: list[Any] = [None] * 100
                    for column_name, value in zip(actual_columns, row):
                        position = position_by_name[column_name]
                        values[position - 1] = _python_value(value)
                    batch.append((output_version_id, *values))
                    if len(batch) >= 1000:
                        connection.executemany(insert_sql, batch)
                        batch.clear()
                if batch:
                    connection.executemany(insert_sql, batch)

                cursor = connection.execute(
                    """INSERT INTO PrepPipeline(
                        task_id, input_version_id, output_version_id, name, description
                    ) VALUES (?, ?, ?, ?, ?)""",
                    (task_id, input_version_id, output_version_id,
                     f"Подготовка данных: {version_name}",
                     f"Создана новая версия после операции «{operation_type}». Исходная версия и её состав признаков сохранены."),
                )
                pipeline_id = int(cursor.lastrowid)
                parameters_text = json.dumps(parameters, ensure_ascii=False, default=str)
                connection.execute(
                    """INSERT INTO PrepStep(
                        pipeline_id, step_number, operation_type, feature_id, method,
                        method_parameters, applied, result
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (pipeline_id, 1, operation_type, feature_id, method, parameters_text, 1, result_text),
                )
        except Exception:
            try:
                file_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return ProcessedVersionResult(
            version_id=output_version_id,
            version_name=version_name,
            file_path=str(file_path),
            dataframe=dataframe.copy(deep=True),
            row_count=info["row_count"],
            missing_count=info["missing_count"],
            duplicate_count=info["duplicate_count"],
        )
