from __future__ import annotations

import math
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from database.db import Database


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
    if len(df.columns) > 40:
        raise ValueError(f"В датасете {len(df.columns)} столбцов. Максимально поддерживается 40.")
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
            q1, q3 = clean.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                result["outlier_count"] = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())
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

                columns = [f"factor_{i}" for i in range(1, 41)]
                insert_sql = ("INSERT INTO Observation(version_id, " + ", ".join(columns) + ") VALUES (" +
                              ", ".join(["?"] * 41) + ")")
                batch = []
                for row in df.itertuples(index=False, name=None):
                    values = [_python_value(v) for v in row[:40]]
                    values.extend([None] * (40 - len(values)))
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
