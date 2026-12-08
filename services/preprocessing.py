from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


SCALER_CLASSES = {
    "StandardScaler": StandardScaler,
    "RobustScaler": RobustScaler,
    "MinMaxScaler": MinMaxScaler,
}


def _validate_new_column(dataframe: pd.DataFrame, column_name: str, max_features: int = 100) -> None:
    if not column_name or not str(column_name).strip():
        raise ValueError("Укажите название нового признака.")
    if column_name in dataframe.columns:
        raise ValueError(f"Столбец «{column_name}» уже существует. Выберите другое название.")
    if len(dataframe.columns) >= max_features:
        raise ValueError(
            f"После добавления нового признака количество столбцов превысит ограничение в {max_features}. "
            "Сначала сократите набор признаков или выберите другой метод кодирования."
        )


def add_one_hot_columns(
    dataframe: pd.DataFrame,
    column: str,
    drop_first: bool = True,
    max_features: int = 100,
    drop_source: bool = True,
) -> dict[str, Any]:
    """Создаёт One-Hot признаки; исходный столбец по умолчанию заменяется кодированными."""
    if column not in dataframe.columns:
        raise ValueError(f"Признак «{column}» отсутствует в данных.")
    series = dataframe[column]
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError("One-Hot Encoding предназначен для категориальных признаков.")
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError("Сначала преобразуйте дату во временные/числовые признаки или категорию.")
    if series.dropna().empty:
        raise ValueError("В выбранном признаке нет непустых категорий.")

    encoded = pd.get_dummies(
        series.astype("object"),
        prefix=str(column),
        prefix_sep="__",
        dummy_na=bool(series.isna().any()),
        drop_first=drop_first,
        dtype="int8",
    )
    new_columns = [str(name) for name in encoded.columns]
    if not new_columns:
        raise ValueError(
            "После исключения первой категории не осталось столбцов. "
            "Отключите параметр «Исключить первую категорию»."
        )
    collisions = [name for name in new_columns if name in dataframe.columns and name != column]
    if collisions:
        raise ValueError("Имена новых признаков уже существуют: " + ", ".join(collisions))
    resulting_count = len(dataframe.columns) - int(drop_source) + len(new_columns)
    if resulting_count > max_features:
        raise ValueError(
            f"Кодирование создаст {len(new_columns)} новых признаков. После "
            f"{'замены исходного столбца' if drop_source else 'добавления'} получится "
            f"{resulting_count} признаков при ограничении {max_features}. Данные не изменены."
        )

    result = dataframe.drop(columns=[column]).copy(deep=True) if drop_source else dataframe.copy(deep=True)
    for name in new_columns:
        result[name] = encoded[name].astype("int8")
    return {
        "dataframe": result,
        "new_columns": new_columns,
        "category_count": int(series.nunique(dropna=True)),
        "missing_count": int(series.isna().sum()),
        "drop_first": bool(drop_first),
        "source_column_removed": bool(drop_source),
    }


def add_binary_columns(
    dataframe: pd.DataFrame,
    column: str,
    max_features: int = 100,
    drop_source: bool = True,
) -> dict[str, Any]:
    """Кодирует категории двоичными разрядами и по умолчанию заменяет исходный столбец."""
    if column not in dataframe.columns:
        raise ValueError(f"Признак «{column}» отсутствует в данных.")
    series = dataframe[column]
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError("Binary Encoding предназначен для категориальных признаков.")
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError("Для дат используйте отдельное преобразование типа.")
    if series.dropna().empty:
        raise ValueError("В выбранном признаке нет непустых категорий.")

    normalized = series.astype("string")
    sentinel = "__MISSING__"
    while sentinel in set(normalized.dropna().astype(str)):
        sentinel += "_"
    normalized = normalized.fillna(sentinel)
    codes, categories = pd.factorize(normalized, sort=True)
    category_count = len(categories)
    bit_count = max(1, int(np.ceil(np.log2(max(category_count, 2)))))
    new_columns = [f"{column}__bin_{index + 1}" for index in range(bit_count)]
    collisions = [name for name in new_columns if name in dataframe.columns and name != column]
    if collisions:
        raise ValueError("Имена новых признаков уже существуют: " + ", ".join(collisions))
    resulting_count = len(dataframe.columns) - int(drop_source) + len(new_columns)
    if resulting_count > max_features:
        raise ValueError(
            f"Binary Encoding создаст {bit_count} новых признака. После кодирования получится "
            f"{resulting_count} признаков при ограничении {max_features}. Данные не изменены."
        )

    result = dataframe.drop(columns=[column]).copy(deep=True) if drop_source else dataframe.copy(deep=True)
    for bit_index, name in enumerate(new_columns):
        result[name] = ((codes >> bit_index) & 1).astype("int8")
    mapping = {str(category): int(code) for code, category in enumerate(categories)}
    return {
        "dataframe": result,
        "new_columns": new_columns,
        "mapping": mapping,
        "category_count": category_count,
        "missing_count": int(series.isna().sum()),
        "source_column_removed": bool(drop_source),
        "bit_count": bit_count,
    }

def add_ordinal_column(
    dataframe: pd.DataFrame,
    column: str,
    category_order: list[str],
    output_column: str | None = None,
    max_features: int = 100,
    drop_source: bool = True,
) -> dict[str, Any]:
    """Создаёт числовой признак по заданному порядку; исходный столбец по умолчанию заменяется."""
    if column not in dataframe.columns:
        raise ValueError(f"Признак «{column}» отсутствует в данных.")
    series = dataframe[column]
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError("Ordinal Encoding предназначен для категориальных признаков.")
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError("Для дат используйте отдельное преобразование типа.")

    order = [str(value).strip() for value in category_order if str(value).strip()]
    if not order:
        raise ValueError("Укажите порядок категорий через символ |.")
    if len(order) != len(set(order)):
        raise ValueError("В порядке категорий обнаружены повторы.")

    observed = [str(value) for value in pd.unique(series.dropna())]
    missing = [value for value in observed if value not in order]
    extra = [value for value in order if value not in observed]
    if missing or extra:
        details = []
        if missing:
            details.append("не указаны: " + ", ".join(missing[:10]))
        if extra:
            details.append("не найдены в данных: " + ", ".join(extra[:10]))
        raise ValueError("Порядок должен содержать все категории ровно по одному разу (" + "; ".join(details) + ").")

    output_name = output_column or f"{column}__ordinal"
    if output_name == column or (output_name in dataframe.columns and output_name != column):
        raise ValueError(f"Название результата «{output_name}» уже занято или совпадает с исходным признаком.")
    resulting_count = len(dataframe.columns) - int(drop_source) + 1
    if resulting_count > max_features:
        raise ValueError(f"После кодирования получится {resulting_count} признаков при ограничении {max_features}.")
    mapping = {value: index for index, value in enumerate(order)}
    encoded = series.map(lambda value: np.nan if pd.isna(value) else mapping[str(value)]).astype(float)
    result = dataframe.drop(columns=[column]).copy(deep=True) if drop_source else dataframe.copy(deep=True)
    result[output_name] = encoded
    return {
        "dataframe": result,
        "new_columns": [output_name],
        "mapping": mapping,
        "missing_count": int(series.isna().sum()),
        "source_column_removed": bool(drop_source),
    }


def _normalize_target_categories(series: pd.Series, sentinel: str = "__MISSING__") -> pd.Series:
    return series.astype("string").fillna(sentinel)


def _fit_target_mapping(
    categories: pd.Series,
    target: pd.Series,
    smoothing: float,
    min_samples_leaf: int,
) -> tuple[dict[str, float], float]:
    global_mean = float(target.mean())
    work = pd.DataFrame({"category": categories.astype(str), "target": target.astype(float)})
    grouped = work.groupby("category", dropna=False)["target"].agg(["mean", "count"])
    weights = 1.0 / (1.0 + np.exp(-(grouped["count"] - min_samples_leaf) / smoothing))
    encoded = global_mean * (1.0 - weights) + grouped["mean"] * weights
    return {str(key): float(value) for key, value in encoded.items()}, global_mean


def target_encode_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    column: str,
    target_column: str,
    smoothing: float = 10.0,
    min_samples_leaf: int = 20,
    n_splits: int = 5,
    random_state: int = 42,
    drop_source: bool = True,
    output_column: str | None = None,
) -> dict[str, Any]:
    """Target Encoding без утечки: OOF для train, mapping полного train для validation/test."""
    for frame_name, frame in (("обучающей", train), ("валидационной", validation), ("тестовой", test)):
        if column not in frame.columns or target_column not in frame.columns:
            raise ValueError(f"В {frame_name} выборке отсутствует признак или целевая переменная.")
    if column == target_column:
        raise ValueError("Нельзя кодировать целевую переменную как фактор.")
    if smoothing <= 0 or not np.isfinite(smoothing):
        raise ValueError("Параметр сглаживания должен быть положительным числом.")
    if min_samples_leaf < 1:
        raise ValueError("Минимальное число объектов в категории должно быть не меньше 1.")
    if n_splits < 2 or len(train) < 2:
        raise ValueError("Для OOF Target Encoding нужно не менее двух объектов и двух фолдов.")

    target = pd.to_numeric(train[target_column], errors="coerce")
    if target.isna().any():
        raise ValueError("В целевой переменной обучающей выборки есть пропуски или нечисловые значения.")
    if not pd.api.types.is_numeric_dtype(target.dtype):
        raise ValueError("Target Encoding для регрессии требует числовую целевую переменную.")
    output_name = output_column or f"{column}__target_encoded"
    for frame_name, frame in (("обучающей", train), ("валидационной", validation), ("тестовой", test)):
        if output_name in frame.columns and output_name != column:
            raise ValueError(f"Столбец результата «{output_name}» уже существует в {frame_name} выборке.")

    combined_values = pd.concat([train[column], validation[column], test[column]], ignore_index=True).astype("string")
    sentinel = "__MISSING__"
    while sentinel in set(combined_values.dropna().astype(str)):
        sentinel += "_"
    train_categories = _normalize_target_categories(train[column], sentinel)
    validation_categories = _normalize_target_categories(validation[column], sentinel)
    test_categories = _normalize_target_categories(test[column], sentinel)
    folds = min(int(n_splits), len(train))
    from sklearn.model_selection import KFold
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    oof_values = np.empty(len(train), dtype=float)
    for fit_indices, holdout_indices in splitter.split(train):
        mapping, global_mean = _fit_target_mapping(
            train_categories.iloc[fit_indices], target.iloc[fit_indices], smoothing, min_samples_leaf
        )
        oof_values[holdout_indices] = (
            train_categories.iloc[holdout_indices].astype(str).map(mapping).fillna(global_mean).to_numpy(dtype=float)
        )

    full_mapping, full_global_mean = _fit_target_mapping(
        train_categories, target, smoothing, min_samples_leaf
    )
    train_result = train.copy(deep=True)
    validation_result = validation.copy(deep=True)
    test_result = test.copy(deep=True)
    train_result[output_name] = oof_values
    validation_result[output_name] = validation_categories.astype(str).map(full_mapping).fillna(full_global_mean).astype(float)
    test_result[output_name] = test_categories.astype(str).map(full_mapping).fillna(full_global_mean).astype(float)
    if drop_source:
        train_result = train_result.drop(columns=[column])
        validation_result = validation_result.drop(columns=[column])
        test_result = test_result.drop(columns=[column])
    return {
        "train": train_result,
        "validation": validation_result,
        "test": test_result,
        "mapping": full_mapping,
        "global_mean": full_global_mean,
        "output_column": output_name,
        "folds": folds,
        "source_column_removed": bool(drop_source),
    }

def convert_feature_type(
    dataframe: pd.DataFrame,
    column: str,
    target_type: str,
    output_column: str | None = None,
    max_features: int = 100,
) -> dict[str, Any]:
    """Создаёт преобразованный столбец, не меняя исходный признак."""
    if column not in dataframe.columns:
        raise ValueError(f"Признак «{column}» отсутствует в данных.")
    suffixes = {
        "Числовой": "numeric",
        "Категориальный": "category",
        "Логический": "boolean",
        "Дата и время": "datetime",
    }
    if target_type not in suffixes:
        raise ValueError("Неизвестный тип данных для преобразования.")
    output_name = output_column or f"{column}__{suffixes[target_type]}"
    _validate_new_column(dataframe, output_name)
    source = dataframe[column]

    try:
        if target_type == "Числовой":
            converted = pd.to_numeric(source, errors="raise")
        elif target_type == "Категориальный":
            converted = source.astype("string")
        elif target_type == "Дата и время":
            converted = pd.to_datetime(source, errors="raise")
        else:
            mapping = {
                "true": True, "false": False, "1": True, "0": False,
                "да": True, "нет": False, "yes": True, "no": False,
            }

            def to_boolean(value):
                if pd.isna(value):
                    return pd.NA
                if isinstance(value, (bool, np.bool_)):
                    return bool(value)
                normalized = str(value).strip().lower()
                if normalized not in mapping:
                    raise ValueError(f"значение {value!r} нельзя однозначно преобразовать в логическое")
                return mapping[normalized]

            converted = source.map(to_boolean).astype("boolean")
    except Exception as exc:
        raise ValueError(f"Не удалось преобразовать «{column}» в тип «{target_type}»: {exc}") from exc

    result = dataframe.copy(deep=True)
    result[output_name] = converted
    return {
        "dataframe": result,
        "new_column": output_name,
        "target_type": target_type,
        "missing_count": int(converted.isna().sum()),
    }


def preview_scaling(
    dataframe: pd.DataFrame,
    columns: list[str],
    method: str,
    preview_rows: int = 100,
) -> pd.DataFrame:
    """Создаёт ознакомительный preview; он не используется как обученный scaler модели."""
    if method not in SCALER_CLASSES:
        raise ValueError(f"Неизвестный метод масштабирования: {method}.")
    if not columns:
        raise ValueError("Выберите хотя бы один числовой признак.")
    missing_columns = [column for column in columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError("Не найдены признаки: " + ", ".join(missing_columns))
    for column in columns:
        if not pd.api.types.is_numeric_dtype(dataframe[column].dtype) or pd.api.types.is_bool_dtype(dataframe[column].dtype):
            raise ValueError(f"Признак «{column}» не является числовым.")

    preview = dataframe.loc[:, columns].head(preview_rows).copy(deep=True)
    for column in columns:
        values = pd.to_numeric(preview[column], errors="coerce").astype(float)
        preview[column] = values
        mask = values.notna()
        if not mask.any():
            continue
        scaler = SCALER_CLASSES[method]()
        transformed = scaler.fit_transform(values.loc[mask].to_numpy().reshape(-1, 1)).ravel()
        preview.loc[mask, column] = transformed
    return preview


def scale_data_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    method: str,
):
    """Обучает scaler только на train и применяет его к validation/test без повторного fit."""
    if method not in SCALER_CLASSES:
        raise ValueError(f"Неизвестный метод масштабирования: {method}.")
    if not columns:
        raise ValueError("Выберите хотя бы один признак для масштабирования.")
    for frame_name, frame in (("обучающей", train), ("валидационной", validation), ("тестовой", test)):
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f"В {frame_name} выборке отсутствуют признаки: " + ", ".join(missing))
        invalid = [column for column in columns if not pd.api.types.is_numeric_dtype(frame[column].dtype)]
        if invalid:
            raise ValueError(f"В {frame_name} выборке есть нечисловые признаки: " + ", ".join(invalid))

    scaler = SCALER_CLASSES[method]()
    train_result = train.copy(deep=True)
    validation_result = validation.copy(deep=True)
    test_result = test.copy(deep=True)
    for frame in (train_result, validation_result, test_result):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    scaler.fit(train_result.loc[:, columns])
    train_result.loc[:, columns] = scaler.transform(train_result.loc[:, columns])
    validation_result.loc[:, columns] = scaler.transform(validation_result.loc[:, columns])
    test_result.loc[:, columns] = scaler.transform(test_result.loc[:, columns])
    return train_result, validation_result, test_result, scaler
