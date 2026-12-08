from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from services.data_analysis import correlation_recommendations, correlation_strength, is_numeric_feature


CORRELATION_METHODS = {
    "pearson": "Пирсона",
    "spearman": "Спирмена",
}


def numeric_factor_names(dataframe: pd.DataFrame, target: str) -> list[str]:
    """Возвращает числовые факторы, доступные для анализа относительно цели."""
    if target not in dataframe.columns:
        raise KeyError(f"Целевая переменная «{target}» отсутствует в текущей версии данных.")
    if not is_numeric_feature(dataframe[target]):
        raise ValueError("Целевая переменная должна быть числовой для линейной регрессии.")
    return [
        str(column)
        for column in dataframe.columns
        if column != target and is_numeric_feature(dataframe[column])
    ]


def _clean_pair(dataframe: pd.DataFrame, feature: str, target: str) -> pd.DataFrame:
    pair = dataframe[[feature, target]].copy()
    for column in (feature, target):
        pair[column] = pd.to_numeric(pair[column], errors="coerce")
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    return pair


def _calculate_pair_test(pair: pd.DataFrame, feature: str, target: str, method: str) -> tuple[float | None, float | None, int]:
    sample_size = int(len(pair))
    if sample_size < 3:
        return None, None, sample_size
    x = pair[feature].to_numpy(dtype=float)
    y = pair[target].to_numpy(dtype=float)
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return None, None, sample_size
    if method == "pearson":
        result = stats.pearsonr(x, y)
    elif method == "spearman":
        result = stats.spearmanr(x, y)
    else:
        raise ValueError("Допустимы только методы Пирсона и Спирмена.")
    coefficient = float(result.statistic)
    p_value = float(result.pvalue)
    if not np.isfinite(coefficient) or not np.isfinite(p_value):
        return None, None, sample_size
    return coefficient, p_value, sample_size


def analyze_factor_correlations(
    dataframe: pd.DataFrame,
    target: str,
    target_threshold: float = 0.30,
    multicollinearity_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Считает Pearson/Spearman и p-value для каждого числового фактора относительно цели."""
    features = numeric_factor_names(dataframe, target)
    if not features:
        raise ValueError("Нет числовых факторов. Сначала закодируйте категориальные признаки на вкладке «Подготовка».")
    if not 0 <= target_threshold <= 1 or not 0 <= multicollinearity_threshold <= 1:
        raise ValueError("Пороговые значения корреляции должны находиться в диапазоне от 0 до 1.")

    numeric_columns = [target, *features]
    numeric_frame = dataframe.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric_frame = numeric_frame.replace([np.inf, -np.inf], np.nan)
    pearson_matrix = numeric_frame.corr(method="pearson", min_periods=3)
    recommendation_rows = correlation_recommendations(
        pearson_matrix,
        target,
        target_threshold=target_threshold,
        multicollinearity_threshold=multicollinearity_threshold,
    )
    recommendation_by_feature = {row["feature"]: row for row in recommendation_rows}

    results: list[dict[str, Any]] = []
    for feature in features:
        pair = _clean_pair(dataframe, feature, target)
        pearson_r, pearson_p, pearson_n = _calculate_pair_test(pair, feature, target, "pearson")
        spearman_rho, spearman_p, spearman_n = _calculate_pair_test(pair, feature, target, "spearman")
        recommendation = recommendation_by_feature.get(feature, {})
        results.append({
            "feature": feature,
            "data_type": str(dataframe[feature].dtype),
            "unique_count": int(dataframe[feature].nunique(dropna=True)),
            "missing_count": int(dataframe[feature].isna().sum()),
            "sample_size": min(pearson_n, spearman_n),
            "pearson_r": pearson_r,
            "pearson_p_value": pearson_p,
            "spearman_rho": spearman_rho,
            "spearman_p_value": spearman_p,
            "strength": correlation_strength(pearson_r) if pearson_r is not None else "Не рассчитана",
            "recommendation": recommendation.get("recommendation", "Недостаточно данных"),
            "reason": recommendation.get(
                "reason",
                "Недостаточно пар наблюдений или вариативности для оценки корреляции.",
            ),
            "highly_correlated_with": recommendation.get("highly_correlated_with", []),
        })
    results.sort(
        key=lambda item: abs(item["pearson_r"]) if item["pearson_r"] is not None else -1,
        reverse=True,
    )
    return results


def test_correlation_hypothesis(
    dataframe: pd.DataFrame,
    feature: str,
    target: str,
    method: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Проверяет двустороннюю гипотезу о нулевой корреляции Пирсона или Спирмена."""
    if method not in CORRELATION_METHODS:
        raise ValueError("Для проверки гипотезы выберите корреляцию Пирсона или Спирмена.")
    if not 0 < float(alpha) < 1:
        raise ValueError("Уровень значимости alpha должен находиться между 0 и 1.")
    if feature == target:
        raise ValueError("Целевая переменная не может выступать собственным фактором.")
    if feature not in dataframe.columns or target not in dataframe.columns:
        raise KeyError("Фактор или целевая переменная отсутствуют в текущей версии данных.")
    if not is_numeric_feature(dataframe[feature]) or not is_numeric_feature(dataframe[target]):
        raise ValueError("Проверка корреляционной гипотезы доступна только для числовых и закодированных факторов.")

    pair = _clean_pair(dataframe, feature, target)
    coefficient, p_value, sample_size = _calculate_pair_test(pair, feature, target, method)
    if coefficient is None or p_value is None:
        raise ValueError(
            f"Недостаточно данных для проверки: нужно не менее 3 пар наблюдений и изменчивость обоих признаков. "
            f"Доступно пар: {sample_size}."
        )

    decision = "Отклонить H0" if p_value <= alpha else "Нет оснований отклонить H0"
    relation = "линейная" if method == "pearson" else "монотонная"
    significance = "статистически значимая" if p_value <= alpha else "статистически значимая связь не подтверждена"
    p_value_text = "< 1e-300" if p_value == 0.0 else (f"{p_value:.3e}" if p_value < 0.0001 else f"{p_value:.5f}")
    conclusion = (
        f"По критерию корреляции {CORRELATION_METHODS[method]} получена {significance} {relation} связь "
        f"между «{feature}» и «{target}»: коэффициент = {coefficient:.5f}, p-value = {p_value_text}, "
        f"n = {sample_size}. Корреляция не доказывает причинно-следственную связь."
    )
    return {
        "feature": feature,
        "target": target,
        "method": method,
        "method_name": CORRELATION_METHODS[method],
        "coefficient": coefficient,
        "p_value": p_value,
        "test_statistic": coefficient,
        "sample_size": sample_size,
        "alpha": float(alpha),
        "decision": decision,
        "conclusion": conclusion,
    }
