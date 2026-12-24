import pandas as pd

from src.analysis import (
    build_preprocessed_frame,
    clean_dataframe,
    fill_missing,
    iqr_outlier_summary,
)
from src.data_loader import infer_types, missing_summary


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "student_id": ["A", "B", "B", "C"],
            "score": [80.0, 90.0, 90.0, 500.0],
            "group": ["X", "Y", "Y", None],
        }
    )


def test_infer_types_converts_numeric_like_text():
    result = infer_types(pd.DataFrame({"score": ["1", "2", None], "label": ["a", "b", "c"]}))
    assert pd.api.types.is_numeric_dtype(result["score"])
    assert result["label"].dtype.name in {"string", "object"}


def test_missing_summary_reports_missing_values():
    summary = missing_summary(sample_frame())
    row = summary.loc[summary["column"] == "group"].iloc[0]
    assert row["missing_count"] == 1
    assert row["missing_percent"] == 25.0


def test_fill_missing_mean_and_drop_rows():
    frame = sample_frame()
    filled = fill_missing(frame, "Mode")
    assert filled["group"].isna().sum() == 0
    assert fill_missing(frame, "Drop rows").shape[0] == 3


def test_iqr_detects_outlier():
    report = iqr_outlier_summary(sample_frame(), ["score"])
    assert int(report.iloc[0]["outliers"]) >= 1


def test_clean_dataframe_removes_duplicates_and_outliers():
    result = clean_dataframe(
        sample_frame(),
        drop_duplicates=True,
        missing_strategy="Mode",
        remove_outliers=True,
        outlier_columns=["score"],
    )
    assert len(result.dataframe) < len(sample_frame())
    assert result.dataframe.duplicated().sum() == 0


def test_preprocessing_one_hot_and_standard_scale():
    processed, metadata = build_preprocessed_frame(
        sample_frame(),
        missing_strategy="Median/Mode",
        encoding="One-Hot Encoding",
        scaling="StandardScaler",
    )
    assert metadata["encoding"] == "One-Hot Encoding"
    assert "group_X" in processed.columns
    assert processed.select_dtypes(include="number").notna().all().all()


def test_infer_types_does_not_turn_invalid_populated_values_into_missing():
    frame = pd.DataFrame({"mixed": ["10", "20", "not available", None]})
    result = infer_types(frame)
    assert result["mixed"].isna().sum() == 1
    assert result["mixed"].astype("string").iloc[2] == "not available"
