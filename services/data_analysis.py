from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd


NUMERIC_MISSING_METHODS = (
    "Удалить строки",
    "Заполнить средним",
    "Заполнить медианой",
    "Заполнить заданным числом",
)
CATEGORICAL_MISSING_METHODS = (
    "Удалить строки",
    "Заполнить модой",
    "Заполнить заданной категорией",
    "Заполнить категорией «Неизвестно»",
)


def is_numeric_feature(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
    )


def missing_values_summary(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    """Возвращает сводку по пропускам без изменения исходного DataFrame."""
    total_rows = len(dataframe)
    result = []
    for column in dataframe.columns:
        count = int(dataframe[column].isna().sum())
        if count:
            result.append({
                "feature": str(column),
                "missing_count": count,
                "missing_percent": (count / total_rows * 100) if total_rows else 0.0,
                "data_type": str(dataframe[column].dtype),
            })
    return result


def available_missing_methods(dataframe: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    selected = list(columns)
    if not selected:
        return []
    if any(column not in dataframe.columns for column in selected):
        raise KeyError("Выбран неизвестный признак.")
    if all(is_numeric_feature(dataframe[column]) for column in selected):
        return list(NUMERIC_MISSING_METHODS)
    if all(not is_numeric_feature(dataframe[column]) for column in selected):
        return list(CATEGORICAL_MISSING_METHODS)
    return ["Удалить строки"]


def preview_missing_operation(
    dataframe: pd.DataFrame,
    columns: Iterable[str],
    method: str,
    value: Any = None,
) -> dict[str, Any]:
    """Строит предварительный результат обработки пропусков."""
    selected = list(dict.fromkeys(columns))
    if not selected:
        raise ValueError("Выберите хотя бы один признак.")
    if any(column not in dataframe.columns for column in selected):
        raise KeyError("Выбран неизвестный признак.")
    allowed = available_missing_methods(dataframe, selected)
    if method not in allowed:
        raise ValueError("Выбранный метод неприменим к указанным признакам.")

    missing_mask = dataframe[selected].isna().any(axis=1)
    affected_rows = int(missing_mask.sum())
    result = dataframe.copy(deep=True)
    filled_values = int(dataframe[selected].isna().sum().sum())

    if method == "Удалить строки":
        result = result.loc[~missing_mask].copy()
    elif method == "Заполнить средним":
        for column in selected:
            numeric_values = pd.to_numeric(result[column], errors="coerce")
            mean_value = numeric_values.mean()
            if pd.isna(mean_value):
                raise ValueError(f"Нельзя вычислить среднее для признака «{column}»: нет непустых значений.")
            result[column] = numeric_values.astype(float).fillna(float(mean_value))
    elif method == "Заполнить медианой":
        for column in selected:
            numeric_values = pd.to_numeric(result[column], errors="coerce")
            median_value = numeric_values.median()
            if pd.isna(median_value):
                raise ValueError(f"Нельзя вычислить медиану для признака «{column}»: нет непустых значений.")
            result[column] = numeric_values.astype(float).fillna(float(median_value))
    elif method == "Заполнить заданным числом":
        if value is None or str(value).strip() == "":
            raise ValueError("Укажите число для заполнения пропусков.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Для числовых признаков необходимо указать число.") from exc
        if not np.isfinite(numeric_value):
            raise ValueError("Значение для заполнения должно быть конечным числом.")
        for column in selected:
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(float).fillna(numeric_value)
    elif method == "Заполнить модой":
        for column in selected:
            modes = result[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(f"Нельзя определить моду признака «{column}»: нет непустых значений.")
            if isinstance(result[column].dtype, pd.CategoricalDtype):
                result[column] = result[column].astype(object)
            result[column] = result[column].fillna(modes.iloc[0])
    elif method == "Заполнить заданной категорией":
        if value is None or str(value) == "":
            raise ValueError("Укажите категорию для заполнения пропусков.")
        for column in selected:
            if isinstance(result[column].dtype, pd.CategoricalDtype):
                result[column] = result[column].astype(object)
            result[column] = result[column].fillna(str(value))
    elif method == "Заполнить категорией «Неизвестно»":
        for column in selected:
            if isinstance(result[column].dtype, pd.CategoricalDtype):
                result[column] = result[column].astype(object)
            result[column] = result[column].fillna("Неизвестно")
    else:
        raise ValueError("Неизвестный метод обработки пропусков.")

    return {
        "dataframe": result,
        "affected_rows": affected_rows,
        "filled_values": filled_values if method != "Удалить строки" else 0,
        "removed_rows": affected_rows if method == "Удалить строки" else 0,
        "remaining_missing": int(result[selected].isna().sum().sum()),
        "row_count_before": int(len(dataframe)),
        "row_count_after": int(len(result)),
    }


def duplicate_mask(dataframe: pd.DataFrame) -> pd.Series:
    """Маска повторных строк: первая встреча каждой строки сохраняется."""
    return dataframe.duplicated(keep="first")


def duplicate_rows(dataframe: pd.DataFrame) -> pd.DataFrame:
    return dataframe.loc[duplicate_mask(dataframe)].copy()


def remove_duplicate_rows(dataframe: pd.DataFrame) -> dict[str, Any]:
    mask = duplicate_mask(dataframe)
    result = dataframe.loc[~mask].copy()
    return {
        "dataframe": result,
        "duplicate_count": int(mask.sum()),
        "row_count_before": int(len(dataframe)),
        "row_count_after": int(len(result)),
    }


def correlation_matrix(dataframe: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Корреляционная матрица только для числовых, не логических признаков."""
    if method not in {"pearson", "spearman"}:
        raise ValueError("Метод корреляции должен быть Pearson или Spearman.")
    columns = [column for column in dataframe.columns if is_numeric_feature(dataframe[column])]
    if len(columns) < 2:
        raise ValueError("Для корреляционного анализа нужны как минимум два числовых признака.")
    numeric = dataframe.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    return numeric.corr(method=method, min_periods=2)


def correlation_strength(value: float) -> str:
    if pd.isna(value):
        return "Не рассчитана"
    magnitude = abs(float(value))
    if magnitude < 0.1:
        return "Практически отсутствует"
    if magnitude < 0.3:
        return "Слабая"
    if magnitude < 0.5:
        return "Умеренная"
    if magnitude < 0.7:
        return "Заметная"
    return "Сильная"


def correlation_recommendations(
    correlation: pd.DataFrame,
    target: str,
    target_threshold: float = 0.30,
    multicollinearity_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Формирует прозрачные подсказки по связи факторов с целью и между собой."""
    if target not in correlation.columns or target not in correlation.index:
        return []
    if not 0 <= target_threshold <= 1 or not 0 <= multicollinearity_threshold <= 1:
        raise ValueError("Пороговые значения корреляции должны находиться в диапазоне от 0 до 1.")
    candidates = correlation[target].drop(labels=[target], errors="ignore").dropna()
    results: list[dict[str, Any]] = []
    for feature, value in candidates.items():
        strength = abs(float(value))
        highly_correlated = []
        for other in correlation.columns:
            if other == feature or other == target or other not in correlation.index:
                continue
            pair_value = correlation.loc[feature, other]
            if pd.notna(pair_value) and abs(float(pair_value)) >= multicollinearity_threshold:
                highly_correlated.append((str(other), float(pair_value)))
        if strength >= target_threshold:
            recommendation = "Кандидат для рассмотрения"
            reason = "Заметная связь с целевой переменной по выбранному методу."
        else:
            recommendation = "Низкий приоритет по корреляции"
            reason = "Связь с целью слабая по выбранному методу; это не является основанием автоматически исключать фактор."
        if highly_correlated:
            peers = sorted(highly_correlated, key=lambda item: abs(item[1]), reverse=True)
            names = ", ".join(f"{name} (r={corr_value:.2f})" for name, corr_value in peers[:3])
            reason += " Обнаружена высокая корреляция с другими факторами: " + names + "; проверьте мультиколлинеарность."
            recommendation = "Кандидат; проверить мультиколлинеарность" if strength >= target_threshold else "Проверить мультиколлинеарность"
        results.append({
            "feature": str(feature),
            "correlation": float(value),
            "absolute_correlation": strength,
            "recommendation": recommendation,
            "reason": reason,
            "highly_correlated_with": [name for name, _ in highly_correlated],
        })
    results.sort(key=lambda item: item["absolute_correlation"], reverse=True)
    return results
