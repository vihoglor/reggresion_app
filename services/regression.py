from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


@dataclass
class RegressionResult:
    target: str
    features: list[str]
    splits: dict[str, pd.Index]
    predictions: dict[str, np.ndarray]
    actuals: dict[str, np.ndarray]
    metrics: dict[str, dict[str, float]]
    coefficients: pd.DataFrame
    intercept: float
    r_squared_train: float
    n_train: int
    n_validation: int
    n_test: int
    model_path: str | None = None
    bootstrap: dict[str, Any] | None = None
    summary_text: str = ""


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    nonzero = np.abs(y_true) > 1e-12
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100) if nonzero.any() else float("nan")
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R²": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "MAPE, %": mape,
    }


def train_regression(
    dataframe: pd.DataFrame,
    target: str,
    features: list[str],
    train_percent: int = 70,
    validation_percent: int = 15,
    test_percent: int = 15,
    random_state: int = 42,
    project_root: str | Path | None = None,
) -> RegressionResult:
    if target not in dataframe.columns:
        raise ValueError("Целевая переменная отсутствует в датасете.")
    features = [f for f in dict.fromkeys(features) if f in dataframe.columns and f != target]
    if not features:
        raise ValueError("Выберите хотя бы один фактор.")
    if train_percent + validation_percent + test_percent != 100:
        raise ValueError("Сумма долей выборок должна составлять 100%.")
    if min(train_percent, validation_percent, test_percent) < 1:
        raise ValueError("Для каждой выборки необходимо выделить не менее 1% данных.")

    work = dataframe[features + [target]].copy()
    for col in work.columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.loc[work[target].notna()]
    if len(work) < 30:
        raise ValueError("После исключения строк без целевого значения осталось слишком мало наблюдений (нужно не менее 30).")
    usable_features = [f for f in features if work[f].notna().any() and work[f].nunique(dropna=True) > 1]
    if not usable_features:
        raise ValueError("Выбранные факторы пустые или не содержат изменяющихся числовых значений.")
    features = usable_features
    X = work[features]
    y = work[target].astype(float)
    indices = work.index

    train_idx, remainder_idx = train_test_split(
        indices, test_size=(100 - train_percent) / 100, random_state=random_state
    )
    validation_share = validation_percent / (validation_percent + test_percent)
    val_idx, test_idx = train_test_split(
        remainder_idx, train_size=validation_share, random_state=random_state
    )
    splits = {"Обучающая": train_idx, "Валидационная": val_idx, "Тестовая": test_idx}

    imputer = SimpleImputer(strategy="median", keep_empty_features=False)
    X_train = pd.DataFrame(imputer.fit_transform(X.loc[train_idx]), columns=features, index=train_idx)
    X_val = pd.DataFrame(imputer.transform(X.loc[val_idx]), columns=features, index=val_idx)
    X_test = pd.DataFrame(imputer.transform(X.loc[test_idx]), columns=features, index=test_idx)
    model = LinearRegression()
    model.fit(X_train, y.loc[train_idx])

    predictions = {
        "Обучающая": model.predict(X_train),
        "Валидационная": model.predict(X_val),
        "Тестовая": model.predict(X_test),
    }
    actuals = {
        "Обучающая": y.loc[train_idx].to_numpy(dtype=float),
        "Валидационная": y.loc[val_idx].to_numpy(dtype=float),
        "Тестовая": y.loc[test_idx].to_numpy(dtype=float),
    }
    metrics = {name: _metrics(actuals[name], predictions[name]) for name in splits}

    design = sm.add_constant(X_train, has_constant="add")
    ols = sm.OLS(y.loc[train_idx], design).fit()
    coef = pd.DataFrame({
        "Фактор": features,
        "Коэффициент": [float(ols.params.get(f, model.coef_[i])) for i, f in enumerate(features)],
        "Стандартная ошибка": [float(ols.bse.get(f, np.nan)) for f in features],
        "t-статистика": [float(ols.tvalues.get(f, np.nan)) for f in features],
        "p-value": [float(ols.pvalues.get(f, np.nan)) for f in features],
        "Нижняя 95%": [float(ols.conf_int().loc[f, 0]) for f in features],
        "Верхняя 95%": [float(ols.conf_int().loc[f, 1]) for f in features],
    })
    result = RegressionResult(
        target=target, features=features, splits=splits, predictions=predictions,
        actuals=actuals, metrics=metrics, coefficients=coef,
        intercept=float(model.intercept_), r_squared_train=float(metrics["Обучающая"]["R²"]),
        n_train=len(train_idx), n_validation=len(val_idx), n_test=len(test_idx),
    )
    if project_root is not None:
        artifact_dir = Path(project_root) / "artifacts" / "models"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / "latest_regression.joblib"
        joblib.dump({"model": model, "imputer": imputer, "features": features, "target": target}, path)
        result.model_path = str(path)
    return result


def run_bootstrap(
    dataframe: pd.DataFrame,
    result: RegressionResult,
    repetitions: int = 200,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    if repetitions < 50:
        raise ValueError("Для Bootstrap используйте не менее 50 повторений.")
    if not 0.5 < confidence < 1:
        raise ValueError("Уровень доверия должен быть между 0.5 и 1.0.")
    rng = np.random.default_rng(random_state)
    train_idx = result.splits["Обучающая"]
    test_idx = result.splits["Тестовая"]
    train = dataframe.loc[train_idx, result.features + [result.target]].copy()
    test = dataframe.loc[test_idx, result.features + [result.target]].copy()
    for col in train.columns:
        train[col] = pd.to_numeric(train[col], errors="coerce")
        test[col] = pd.to_numeric(test[col], errors="coerce")
    train = train.replace([np.inf, -np.inf], np.nan)
    test = test.replace([np.inf, -np.inf], np.nan)
    train = train.loc[train[result.target].notna()]
    test = test.loc[test[result.target].notna()]
    metric_samples: dict[str, list[float]] = {k: [] for k in ("MAE", "RMSE", "R²")}
    coef_samples: dict[str, list[float]] = {f: [] for f in result.features}
    successful = 0
    for _ in range(repetitions):
        positions = rng.integers(0, len(train), size=len(train))
        sample = train.iloc[positions]
        if sample[result.target].nunique() < 2:
            continue
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        try:
            x_train = imputer.fit_transform(sample[result.features])
            x_test = imputer.transform(test[result.features])
            model = LinearRegression().fit(x_train, sample[result.target].astype(float))
            pred = model.predict(x_test)
            met = _metrics(test[result.target].to_numpy(dtype=float), pred)
            for key in metric_samples:
                if np.isfinite(met[key]):
                    metric_samples[key].append(met[key])
            for feature, value in zip(result.features, model.coef_):
                coef_samples[feature].append(float(value))
            successful += 1
        except (ValueError, FloatingPointError):
            continue
    if successful < max(20, int(repetitions * 0.5)):
        raise ValueError("Слишком мало успешных Bootstrap-повторений. Проверьте данные и факторы.")
    alpha = (1 - confidence) / 2
    intervals: dict[str, dict[str, float | int]] = {}
    for name, values in metric_samples.items():
        if values:
            intervals[f"Метрика: {name}"] = {
                "lower": float(np.quantile(values, alpha)),
                "upper": float(np.quantile(values, 1 - alpha)),
                "successful": len(values),
            }
    for name, values in coef_samples.items():
        if values:
            intervals[f"Коэффициент: {name}"] = {
                "lower": float(np.quantile(values, alpha)),
                "upper": float(np.quantile(values, 1 - alpha)),
                "successful": len(values),
            }
    return {"repetitions": repetitions, "confidence": confidence, "method": "Процентильный",
            "successful": successful, "intervals": intervals}


def build_interpretation(result: RegressionResult) -> str:
    test_metrics = result.metrics["Тестовая"]
    r2 = test_metrics["R²"]
    if r2 >= 0.7:
        quality = "модель объясняет значительную часть вариации целевой переменной"
    elif r2 >= 0.4:
        quality = "модель объясняет умеренную часть вариации целевой переменной"
    elif r2 >= 0:
        quality = "объясняющая способность модели на тестовой выборке невысокая"
    else:
        quality = "на тестовой выборке модель работает хуже простого прогноза средним значением"
    lines = [
        f"Целевая переменная: {result.target}.",
        f"В модель включено факторов: {len(result.features)} ({', '.join(result.features)}).",
        f"Разбиение: обучающая — {result.n_train}, валидационная — {result.n_validation}, тестовая — {result.n_test} наблюдений.",
        f"На тестовой выборке R² = {r2:.4f}; {quality}.",
        f"Средняя абсолютная ошибка (MAE) = {test_metrics['MAE']:.4f}; RMSE = {test_metrics['RMSE']:.4f}.",
        "",
        "Коэффициенты модели:",
    ]
    for _, row in result.coefficients.iterrows():
        direction = "положительная" if row["Коэффициент"] > 0 else "отрицательная"
        significance = "статистически значим" if pd.notna(row["p-value"]) and row["p-value"] < 0.05 else "не показал статистическую значимость на уровне 0,05"
        lines.append(f"• {row['Фактор']}: {row['Коэффициент']:.4f} ({direction} связь), p-value = {row['p-value']:.4g}; коэффициент {significance}.")
    return "\n".join(lines)


def save_result_summary(result: RegressionResult, project_root: str | Path) -> str:
    output = Path(project_root) / "artifacts" / "models" / "latest_result.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target": result.target, "features": result.features,
        "split_sizes": {"train": result.n_train, "validation": result.n_validation, "test": result.n_test},
        "metrics": result.metrics, "intercept": result.intercept,
        "coefficients": result.coefficients.to_dict(orient="records"),
        "bootstrap": result.bootstrap,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    return str(output)


def persist_regression_result(database, task_id: int, version_id: int, dataframe: pd.DataFrame,
                              result: RegressionResult, random_state: int = 42) -> int:
    """Сохраняет разбиение, модель, прогнозы и метрики в существующие сущности SQLite."""
    with database.connect() as connection:
        task = connection.execute("SELECT dataset_id FROM Task WHERE task_id=?", (task_id,)).fetchone()
        version = connection.execute("SELECT dataset_id FROM DataVersion WHERE version_id=?", (version_id,)).fetchone()
        if task is None or version is None or int(task["dataset_id"]) != int(version["dataset_id"]):
            raise ValueError("Задача и версия данных не найдены или относятся к разным датасетам.")
        dataset_id = int(task["dataset_id"])
        feature_rows = connection.execute(
            "SELECT feature_id, source_column FROM Feature WHERE dataset_id=?", (dataset_id,)
        ).fetchall()
        feature_ids = {str(row["source_column"]): int(row["feature_id"]) for row in feature_rows}
        missing_ids = [name for name in result.features if name not in feature_ids]
        if missing_ids:
            raise ValueError("Не найдены идентификаторы факторов в базе: " + ", ".join(missing_ids))
        obs_rows = connection.execute(
            "SELECT observation_id FROM Observation WHERE version_id=? ORDER BY observation_id", (version_id,)
        ).fetchall()
        if len(obs_rows) != len(dataframe):
            raise ValueError("Количество объектов в базе не совпадает с текущей версией датасета.")
        observation_ids = np.asarray([int(row["observation_id"]) for row in obs_rows], dtype=np.int64)
        cursor = connection.execute(
            "INSERT INTO DataSplit(task_id, version_id, method, random_state, shuffle) VALUES (?, ?, ?, ?, 1)",
            (task_id, version_id, "Случайное разбиение на обучающую, валидационную и тестовую выборки", random_state),
        )
        split_id = int(cursor.lastrowid)
        sample_ids: dict[str, int] = {}
        usable_count = result.n_train + result.n_validation + result.n_test
        for name, share in (("Обучающая", result.n_train / usable_count * 100),
                            ("Валидационная", result.n_validation / usable_count * 100),
                            ("Тестовая", result.n_test / usable_count * 100)):
            cur = connection.execute(
                "INSERT INTO Sample(split_id, sample_type, share_percent, object_count) VALUES (?, ?, ?, ?)",
                (split_id, name, share, len(result.splits[name])),
            )
            sample_ids[name] = int(cur.lastrowid)
        for name, index_values in result.splits.items():
            positions = dataframe.index.get_indexer(index_values)
            if (positions < 0).any():
                raise ValueError("Не удалось сопоставить строки выборки с объектами базы данных.")
            connection.executemany(
                "INSERT INTO SampleMember(sample_id, observation_id) VALUES (?, ?)",
                [(sample_ids[name], int(observation_ids[pos])) for pos in positions],
            )
        model_cursor = connection.execute(
            "INSERT INTO RegressionModel(task_id, split_id, algorithm, model_path, training_status) VALUES (?, ?, ?, ?, ?)",
            (task_id, split_id, "Множественная линейная регрессия", result.model_path, "Обучена"),
        )
        model_id = int(model_cursor.lastrowid)
        params = [(model_id, "Целевая переменная", result.target, "строка"),
                  (model_id, "Свободный член", str(result.intercept), "число"),
                  (model_id, "Факторы", json.dumps(result.features, ensure_ascii=False), "список")]
        connection.executemany(
            "INSERT INTO ModelParameter(model_id, name, value, value_type) VALUES (?, ?, ?, ?)", params
        )
        model_factor_ids: dict[str, int] = {}
        for ordinal, (_, row) in enumerate(result.coefficients.iterrows(), start=1):
            cur = connection.execute(
                "INSERT INTO ModelFactor(model_id, feature_id, ordinal, coefficient, std_error, t_stat, p_value) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (model_id, feature_ids[row["Фактор"]], ordinal, float(row["Коэффициент"]),
                 None if pd.isna(row["Стандартная ошибка"]) else float(row["Стандартная ошибка"]),
                 None if pd.isna(row["t-статистика"]) else float(row["t-статистика"]),
                 None if pd.isna(row["p-value"]) else float(row["p-value"])),
            )
            model_factor_ids[str(row["Фактор"])] = int(cur.lastrowid)
        evaluation_ids: dict[tuple[str, str], int] = {}
        for sample_name in result.splits:
            actual = result.actuals[sample_name]
            predicted = result.predictions[sample_name]
            positions = dataframe.index.get_indexer(result.splits[sample_name])
            prediction_rows = []
            for i, pos in enumerate(positions):
                residual = float(actual[i] - predicted[i])
                prediction_rows.append((model_id, sample_ids[sample_name], int(observation_ids[pos]),
                                        float(actual[i]), float(predicted[i]), residual, abs(residual)))
            connection.executemany(
                "INSERT INTO Prediction(model_id, sample_id, observation_id, actual_value, predicted_value, residual, absolute_error) VALUES (?, ?, ?, ?, ?, ?, ?)",
                prediction_rows,
            )
            for metric_name, metric_value in result.metrics[sample_name].items():
                if np.isfinite(metric_value):
                    cur = connection.execute(
                        "INSERT INTO EvaluationResult(model_id, sample_id, metric_name, metric_value) VALUES (?, ?, ?, ?)",
                        (model_id, sample_ids[sample_name], metric_name, float(metric_value)),
                    )
                    evaluation_ids[(sample_name, metric_name)] = int(cur.lastrowid)
        summary = build_interpretation(result)
        connection.execute(
            "INSERT INTO Interpretation(model_id, feature_id, interpretation_type, text, practical_conclusion, recommendation) VALUES (?, NULL, ?, ?, ?, ?)",
            (model_id, "Общее заключение", summary, f"R² на тестовой выборке: {result.metrics['Тестовая']['R²']:.4f}",
             "Оценивать модель по тестовой выборке; не трактовать корреляции как доказательство причинности."),
        )
        result.database_model_id = model_id
        result.database_split_id = split_id
        result.database_sample_ids = sample_ids
        result.database_model_factor_ids = model_factor_ids
        result.database_evaluation_ids = evaluation_ids
        return model_id


def persist_bootstrap_result(database, result: RegressionResult) -> None:
    """Сохраняет Bootstrap-интервалы в BootstrapRun и BootstrapCI."""
    if not result.bootstrap or not getattr(result, "database_model_id", None):
        return
    model_id = result.database_model_id
    sample_id = result.database_sample_ids["Тестовая"]
    with database.connect() as connection:
        cur = connection.execute(
            "INSERT INTO BootstrapRun(model_id, sample_id, repetitions, confidence_level, interval_method, resampling_unit, random_state) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (model_id, sample_id, result.bootstrap["repetitions"], result.bootstrap["confidence"],
             result.bootstrap["method"], "Строки тестовой выборки и обучающей выборки", 42),
        )
        bootstrap_id = int(cur.lastrowid)
        for name, bounds in result.bootstrap["intervals"].items():
            if name.startswith("Метрика: "):
                metric = name.split(": ", 1)[1]
                evaluation_id = result.database_evaluation_ids.get(("Тестовая", metric))
                if evaluation_id is None:
                    continue
                connection.execute(
                    "INSERT INTO BootstrapCI(bootstrap_id, evaluation_id, model_factor_id, result_type, lower_bound, upper_bound, successful_repetitions) VALUES (?, ?, NULL, ?, ?, ?, ?)",
                    (bootstrap_id, evaluation_id, "Метрика", bounds["lower"], bounds["upper"], bounds["successful"]),
                )
            elif name.startswith("Коэффициент: "):
                feature = name.split(": ", 1)[1]
                factor_id = result.database_model_factor_ids.get(feature)
                if factor_id is None:
                    continue
                connection.execute(
                    "INSERT INTO BootstrapCI(bootstrap_id, evaluation_id, model_factor_id, result_type, lower_bound, upper_bound, successful_repetitions) VALUES (?, NULL, ?, ?, ?, ?, ?)",
                    (bootstrap_id, factor_id, "Коэффициент", bounds["lower"], bounds["upper"], bounds["successful"]),
                )
