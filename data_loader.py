from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO
import re

import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
DATE_TOKEN_PATTERN = re.compile(r"\d{1,4}[-/:]\d{1,2}(?:[-/:]\d{1,4})?")


def read_dataset(source: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel dataset from a path or uploaded file."""
    source_name = filename or getattr(source, "name", str(source))
    suffix = Path(source_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")

    if suffix == ".csv":
        return pd.read_csv(source, low_memory=False)
    return pd.read_excel(source)


def infer_types(df: pd.DataFrame) -> pd.DataFrame:
    """Infer safe numeric/date types without turning valid values into missing data."""
    result = df.copy()
    for column in result.columns:
        series = result[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue

        text = non_null.astype("string").str.strip()
        numeric_text = text.str.replace(",", "", regex=False)
        numeric = pd.to_numeric(numeric_text, errors="coerce")
        # Never infer a type if doing so would silently convert a populated cell to NaN.
        if numeric.notna().sum() == len(non_null):
            converted = pd.to_numeric(series.astype("string").str.replace(",", "", regex=False), errors="coerce")
            result[column] = converted
            continue

        if _looks_date_like(non_null):
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            if parsed.notna().sum() == len(non_null):
                result[column] = pd.to_datetime(series, errors="coerce", format="mixed")
    return result.convert_dtypes()


def dataframe_from_bytes(data: bytes, filename: str) -> pd.DataFrame:
    return read_dataset(BytesIO(data), filename=filename)


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_percent": (df.isna().mean().values * 100).round(2),
            "dtype": [str(dtype) for dtype in df.dtypes],
            "unique_values": [df[column].nunique(dropna=True) for column in df.columns],
        }
    )
    return summary.sort_values(["missing_count", "column"], ascending=[False, True]).reset_index(
        drop=True
    )


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in df.columns:
        series = df[column]
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "role": "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical",
                "non_null": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "sample_values": ", ".join(map(str, series.dropna().head(3).tolist())),
            }
        )
    return pd.DataFrame(rows)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in numeric_columns(df)]


def _looks_date_like(series: pd.Series) -> bool:
    """Avoid expensive date parsing for ordinary categorical text."""
    tokens = series.astype(str).str.contains(DATE_TOKEN_PATTERN, regex=True)
    return bool(tokens.mean() >= 0.50)
