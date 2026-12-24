from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from .data_loader import categorical_columns, numeric_columns


DATE_TOKEN_PATTERN = re.compile(r"\d{1,4}[-/:]\d{1,2}(?:[-/:]\d{1,4})?")


@dataclass
class CleaningResult:
    dataframe: pd.DataFrame
    log: list[str]
    outlier_summary: pd.DataFrame


def iqr_outlier_summary(df: pd.DataFrame, columns: Iterable[str] | None = None) -> pd.DataFrame:
    selected = list(columns) if columns is not None else numeric_columns(df)
    rows: list[dict[str, object]] = []
    for column in selected:
        if column not in df or not pd.api.types.is_numeric_dtype(df[column]):
            continue
        series = df[column].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[column] < lower) | (df[column] > upper)
        rows.append(
            {
                "column": column,
                "q1": round(float(q1), 4),
                "q3": round(float(q3), 4),
                "lower_bound": round(float(lower), 4),
                "upper_bound": round(float(upper), 4),
                "outliers": int(mask.sum()),
                "outlier_percent": round(float(mask.mean() * 100), 2),
            }
        )
    return pd.DataFrame(rows)


def clean_dataframe(
    df: pd.DataFrame,
    *,
    infer_data_types: bool = True,
    drop_duplicates: bool = True,
    missing_strategy: str = "No change",
    missing_constant: str = "Unknown",
    remove_outliers: bool = False,
    outlier_columns: Iterable[str] | None = None,
) -> CleaningResult:
    result = df.copy()
    log: list[str] = []

    if infer_data_types:
        before_types = result.dtypes.astype(str)
        result = _infer_types_local(result)
        changed = int((before_types != result.dtypes.astype(str)).sum())
        if changed:
            log.append(f"Automatically converted {changed} column data type(s).")

    if drop_duplicates:
        before = len(result)
        result = result.drop_duplicates().reset_index(drop=True)
        removed = before - len(result)
        log.append(f"Removed {removed:,} duplicate row(s).")

    if missing_strategy != "No change":
        before_missing = int(result.isna().sum().sum())
        result = fill_missing(result, missing_strategy, missing_constant)
        after_missing = int(result.isna().sum().sum())
        log.append(
            f"Handled {before_missing - after_missing:,} missing cell(s) using {missing_strategy.lower()}."
        )

    outlier_summary = iqr_outlier_summary(result, outlier_columns)
    if remove_outliers and not outlier_summary.empty:
        selected = list(outlier_columns) if outlier_columns is not None else numeric_columns(result)
        mask = pd.Series(False, index=result.index)
        for column in selected:
            if column not in result or not pd.api.types.is_numeric_dtype(result[column]):
                continue
            values = result[column].dropna()
            if values.empty:
                continue
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            mask |= (result[column] < q1 - 1.5 * iqr) | (result[column] > q3 + 1.5 * iqr)
        removed = int(mask.sum())
        result = result.loc[~mask].reset_index(drop=True)
        log.append(f"Removed {removed:,} row(s) containing IQR outliers.")
    elif not outlier_summary.empty:
        detected = int(outlier_summary["outliers"].sum())
        log.append(f"Detected {detected:,} IQR outlier flag(s); no rows were removed.")

    return CleaningResult(result, log, outlier_summary)


def _infer_types_local(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in result.columns:
        series = result[column]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna()
            if len(non_null) == 0:
                continue
            numeric = pd.to_numeric(non_null.astype(str).str.replace(",", ""), errors="coerce")
            if numeric.notna().mean() >= 0.90:
                result[column] = pd.to_numeric(
                    series.astype(str).str.replace(",", ""), errors="coerce"
                )
                continue
            date_like = non_null.astype(str).str.contains(DATE_TOKEN_PATTERN, regex=True).mean() >= 0.50
            if date_like:
                parsed_dates = pd.to_datetime(non_null, errors="coerce")
                if parsed_dates.notna().mean() >= 0.90:
                    result[column] = pd.to_datetime(series, errors="coerce")
    return result.convert_dtypes()


def fill_missing(df: pd.DataFrame, strategy: str, constant: str = "Unknown") -> pd.DataFrame:
    result = df.copy()
    if strategy == "Drop rows":
        return result.dropna().reset_index(drop=True)
    for column in result.columns:
        if not result[column].isna().any():
            continue
        if strategy == "Mean" and pd.api.types.is_numeric_dtype(result[column]):
            fill_value = result[column].mean()
            if pd.notna(fill_value):
                result[column] = result[column].fillna(fill_value)
        elif strategy == "Median" and pd.api.types.is_numeric_dtype(result[column]):
            fill_value = result[column].median()
            if pd.notna(fill_value):
                result[column] = result[column].fillna(fill_value)
        elif strategy in {"Mean", "Median", "Mode"}:
            mode = result[column].mode(dropna=True)
            if not mode.empty:
                result[column] = result[column].fillna(mode.iloc[0])
        elif strategy == "Constant":
            value: object = constant
            if pd.api.types.is_numeric_dtype(result[column]):
                try:
                    value = float(constant)
                except ValueError:
                    value = 0
            result[column] = result[column].fillna(value)
        elif strategy == "Forward fill":
            result[column] = result[column].ffill()
    return result


def groupby_aggregate(
    df: pd.DataFrame, group_column: str, value_column: str, aggregation: str
) -> pd.DataFrame:
    if group_column not in df or value_column not in df:
        return pd.DataFrame()
    grouped = df.groupby(group_column, dropna=False)[value_column]
    if aggregation == "count":
        result = grouped.count()
    else:
        result = getattr(grouped, aggregation)()
    return result.reset_index(name=f"{aggregation}_{value_column}").sort_values(
        f"{aggregation}_{value_column}", ascending=False
    )


def build_preprocessed_frame(
    df: pd.DataFrame,
    *,
    missing_strategy: str = "Median/Mode",
    encoding: str = "None",
    scaling: str = "None",
) -> tuple[pd.DataFrame, dict[str, object]]:
    work = df.copy()
    if missing_strategy == "Drop rows":
        work = work.dropna().reset_index(drop=True)
    else:
        for column in work.columns:
            if not work[column].isna().any():
                continue
            if pd.api.types.is_numeric_dtype(work[column]):
                fill_value = work[column].median() if missing_strategy == "Median/Mode" else work[column].mean()
                if pd.isna(fill_value):
                    # An entirely empty numeric column has no statistic to impute with.
                    work[column] = work[column].fillna(0)
                else:
                    work[column] = work[column].fillna(fill_value)
            else:
                mode = work[column].mode(dropna=True)
                work[column] = work[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    metadata: dict[str, object] = {"encoding": encoding, "scaling": scaling}
    categorical = categorical_columns(work)
    numeric = numeric_columns(work)

    if encoding == "Label Encoding":
        encoder_maps: dict[str, dict[str, int]] = {}
        for column in categorical:
            encoder = LabelEncoder()
            values = work[column].astype(str)
            work[column] = encoder.fit_transform(values)
            encoder_maps[column] = {label: int(index) for index, label in enumerate(encoder.classes_)}
        metadata["label_maps"] = encoder_maps
    elif encoding == "One-Hot Encoding" and categorical:
        work = pd.get_dummies(work, columns=categorical, dtype=int)

    numeric_after = work.select_dtypes(include=np.number).columns.tolist()
    if scaling != "None" and numeric_after:
        scaler = StandardScaler() if scaling == "StandardScaler" else MinMaxScaler()
        work[numeric_after] = scaler.fit_transform(work[numeric_after])

    return work, metadata


def numeric_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    if numeric.empty:
        return pd.DataFrame()
    stats = numeric.describe().T
    stats["median"] = numeric.median()
    stats["mode"] = [
        series.mode(dropna=True).iloc[0] if not series.mode(dropna=True).empty else np.nan
        for _, series in numeric.items()
    ]
    return stats[["count", "mean", "median", "mode", "std", "min", "max"]].round(3)
