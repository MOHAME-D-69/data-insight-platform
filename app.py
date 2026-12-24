from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import (
    build_preprocessed_frame,
    clean_dataframe,
    groupby_aggregate,
    iqr_outlier_summary,
    numeric_descriptive_stats,
)
from src.data_loader import (
    categorical_columns,
    column_profile,
    infer_types,
    missing_summary,
    numeric_columns,
    read_dataset,
)
from src.reporting import html_report, pdf_report, quality_report


PROJECT_DIR = Path(__file__).resolve().parent
MAX_CHART_ROWS = 15_000
MAX_CATEGORY_LEVELS = 50

st.set_page_config(
    page_title="Data Insight Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_uploaded(data: bytes, filename: str) -> pd.DataFrame:
    return infer_types(read_dataset(BytesIO(data), filename=filename))


def init_state() -> None:
    if "dataframe" not in st.session_state:
        st.session_state.dataframe = None
        st.session_state.original_dataframe = None
        st.session_state.source_name = ""
        st.session_state.cleaning_log = []
        st.session_state.last_chart = None
        st.session_state.uploaded_fingerprint = None


def apply_uploaded_file() -> None:
    uploaded = st.session_state.get("uploaded_file")
    if uploaded is None:
        return
    import hashlib
    data = uploaded.getvalue()
    fingerprint = (uploaded.name, hashlib.sha256(data).hexdigest())
    if st.session_state.get("uploaded_fingerprint") == fingerprint:
        return
    try:
        original_frame = read_dataset(BytesIO(data), filename=uploaded.name)
        frame = infer_types(original_frame)
        st.session_state.original_dataframe = original_frame.copy(deep=True)
        st.session_state.dataframe = frame
        st.session_state.source_name = uploaded.name
        st.session_state.cleaning_log = [f"Loaded uploaded dataset: {uploaded.name}."]
        st.session_state.pop("preprocessed", None)
        st.session_state.uploaded_fingerprint = fingerprint
        st.session_state.filter_version = st.session_state.get("filter_version", 0) + 1
        st.session_state.pop("preprocessed", None)
        st.session_state.last_chart = None
        st.success(f"Loaded {uploaded.name}.")
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")


def dataframe_to_excel(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="data")
    return output.getvalue()


def download_button(label: str, data: bytes | str, filename: str, mime: str) -> None:
    st.download_button(label, data=data, file_name=filename, mime=mime, use_container_width=True)


def filtered_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply optional filters to the entire dataset, never a sample."""
    filtered = df
    version = st.session_state.get("filter_version", 0)
    with st.sidebar.expander("Filters — all columns", expanded=True):
        if st.button("Clear all filters", key="clear_filters"):
            st.session_state.filter_version = version + 1
            st.rerun()
        columns = st.multiselect("Columns to filter", list(df.columns), key=f"filter_cols_{version}")
        for i, column in enumerate(columns):
            series = df[column]
            key = f"filter_{version}_{i}_{column}"
            st.markdown(f"**{column}**")
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                values = series.dropna()
                if values.empty:
                    st.caption("No non-missing numeric values.")
                    continue
                lo = st.number_input("Minimum (inclusive)", value=float(values.min()), key=key+"_min")
                hi = st.number_input("Maximum (inclusive)", value=float(values.max()), key=key+"_max")
                include_missing = st.checkbox("Include missing values", value=True, key=key+"_missing")
                mask = series.between(lo, hi).fillna(False)
                if include_missing:
                    mask = mask | series.isna()
                filtered = filtered.loc[mask]
            else:
                # No category or column cap. Text search also works for IDs and dates.
                mode = st.selectbox("Filter mode", ["Contains text", "Exact values"], key=key+"_mode")
                if mode == "Contains text":
                    query = st.text_input("Search (case insensitive)", key=key+"_text")
                    if query:
                        filtered = filtered.loc[series.astype("string").str.contains(query, case=False, regex=False, na=False)]
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    selected = st.multiselect("Values (empty = all)", options, key=key+"_values")
                    if selected:
                        filtered = filtered.loc[series.astype("string").isin(selected)]
                if st.checkbox("Missing values only", key=key+"_onlymissing"):
                    filtered = filtered.loc[series.isna()]
    return filtered


def metric_value(df: pd.DataFrame, column: str, operation: str = "mean") -> str:
    if column not in df or not pd.api.types.is_numeric_dtype(df[column]):
        return "N/A"
    value = getattr(df[column], operation)()
    return "N/A" if pd.isna(value) else f"{value:,.2f}"


def low_cardinality_categorical_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in categorical_columns(df)
        if 1 < df[column].nunique(dropna=True) <= MAX_CATEGORY_LEVELS
    ]


def chart_ready_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """All charts use every filtered row; no random sampling."""
    return df, False


def top_category_frame(df: pd.DataFrame, column: str, limit: int = 30) -> pd.DataFrame:
    # Preserve every category and every row.
    return df


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_column: str | None,
    y_column: str | None,
    color_column: str | None,
    bins: int = 30,
) -> go.Figure:
    if chart_type == "Histogram":
        figure = px.histogram(df, x=x_column, color=color_column, nbins=bins, template="plotly_white")
    elif chart_type == "Bar Chart":
        df = top_category_frame(df, x_column)
        if y_column and y_column in numeric_columns(df):
            group_columns = [x_column] + ([color_column] if color_column else [])
            summary = df.groupby(group_columns, dropna=False)[y_column].mean().reset_index()
            summary = summary.sort_values(y_column, ascending=False)
            figure = px.bar(summary, x=x_column, y=y_column, color=color_column, template="plotly_white")
        else:
            if color_column:
                summary = (
                    df.assign(_value=df[x_column].astype(str))
                    .groupby(["_value", color_column], dropna=False)
                    .size()
                    .reset_index(name="count")
                    .rename(columns={"_value": x_column})
                )
                figure = px.bar(summary, x=x_column, y="count", color=color_column, template="plotly_white")
            else:
                summary = df[x_column].astype(str).value_counts().reset_index()
                summary.columns = [x_column, "count"]
                figure = px.bar(summary, x=x_column, y="count", template="plotly_white")
    elif chart_type == "Pie Chart":
        df = top_category_frame(df, x_column, limit=20)
        summary = df[x_column].astype(str).value_counts().reset_index()
        summary.columns = [x_column, "count"]
        figure = px.pie(summary, names=x_column, values="count", hole=0.35, template="plotly_white")
    elif chart_type == "Box Plot":
        figure = px.box(
            df,
            x=x_column if x_column and x_column != y_column else None,
            y=y_column,
            color=color_column,
            points="outliers",
            template="plotly_white",
        )
    elif chart_type == "Scatter Plot":
        figure = px.scatter(
            df,
            x=x_column,
            y=y_column,
            color=color_column,
            template="plotly_white",
        )
    elif chart_type == "Line Chart":
        line_columns = [column for column in [x_column, y_column, color_column] if column]
        line_df = df[line_columns].dropna(subset=[x_column, y_column]).copy()
        line_df = line_df.sort_values(x_column, kind="stable")
        figure = px.line(line_df, x=x_column, y=y_column, color=color_column, markers=True, template="plotly_white")
    else:
        correlation = df[numeric_columns(df)].corr(numeric_only=True)
        figure = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="Tealrose",
            zmin=-1,
            zmax=1,
            aspect="auto",
            template="plotly_white",
        )
    figure.update_layout(
        height=560,
        margin=dict(l=20, r=20, t=60, b=20),
        title=chart_type,
        legend_title_text="",
    )
    return figure


def render_header(df: pd.DataFrame) -> None:
    st.markdown(
        """
        <style>
          .hero {
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
            border-radius: 18px;
            background: linear-gradient(135deg, #0F766E 0%, #155E75 100%);
            color: white;
            box-shadow: 0 10px 30px rgba(15, 118, 110, 0.18);
          }
          .hero h1 { color: white; margin: 0.35rem 0 0.4rem 0; }
          .hero p { color: #E6FFFA; margin: 0; font-size: 1.05rem; }
          .eyebrow { color: #99F6E4; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.12em; }
        </style>
        <div class="hero">
          <div class="eyebrow">AUTOMATED DATA ANALYSIS & VISUALIZATION</div>
          <h1>Data Insight Platform</h1>
          <p>Clean, understand, visualize, preprocess, and export any CSV or Excel dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    working = st.session_state.get("dataframe")
    original = st.session_state.get("original_dataframe")
    working = working if isinstance(working, pd.DataFrame) else df
    original = original if isinstance(original, pd.DataFrame) else working
    original_quality = quality_report(original)
    working_quality = quality_report(working)
    cards = st.columns(7)
    cards[0].metric("Original rows", f"{original_quality['rows']:,}")
    cards[1].metric("Working rows", f"{working_quality['rows']:,}")
    cards[2].metric("Filtered rows", f"{len(df):,}")
    cards[3].metric("Original missing cells", f"{original_quality['missing_cells']:,}")
    cards[4].metric("Working missing cells", f"{working_quality['missing_cells']:,}")
    cards[5].metric("Duplicate rows", f"{working_quality['duplicate_rows']:,}")
    cards[6].metric("Columns", f"{working_quality['columns']:,}")


def render_dashboard(df: pd.DataFrame) -> None:
    st.subheader("Dashboard")
    st.caption("A quick profile of the current dataset with key metrics and distributions.")

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Numeric distributions")
        numeric = numeric_columns(df)
        if numeric:
            selected = st.selectbox("Metric", numeric, key="dashboard_numeric")
            st.plotly_chart(
                px.histogram(df, x=selected, nbins=30, marginal="box", template="plotly_white"),
                use_container_width=True,
            )
    with right:
        st.markdown("#### Category balance")
        categorical = low_cardinality_categorical_columns(df) or categorical_columns(df)
        if categorical:
            category = st.selectbox("Category", categorical, key="dashboard_category")
            counts = df[category].astype(str).value_counts().reset_index()
            counts.columns = [category, "count"]
            st.plotly_chart(
                px.bar(counts, x="count", y=category, orientation="h", template="plotly_white"),
                use_container_width=True,
            )
        else:
            st.info("No categorical columns detected.")


def render_explorer(df: pd.DataFrame) -> None:
    st.subheader("Data Explorer")
    st.caption("Inspect dimensions, types, rows, missing values, and descriptive statistics.")
    tabs = st.tabs(["Overview", "Column profile", "First & last rows", "Descriptive statistics"])
    with tabs[0]:
        st.write(f"**Shape:** {df.shape[0]:,} rows × {df.shape[1]:,} columns")
        st.dataframe(missing_summary(df), use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(column_profile(df), use_container_width=True, hide_index=True)
    with tabs[2]:
        st.markdown("**First rows**")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        st.markdown("**Last rows**")
        st.dataframe(df.tail(10), use_container_width=True, hide_index=True)
    with tabs[3]:
        stats = numeric_descriptive_stats(df)
        if stats.empty:
            st.info("No numeric columns detected.")
        else:
            st.dataframe(stats, use_container_width=True)


def render_cleaning(df: pd.DataFrame) -> None:
    st.subheader("Data Cleaning")
    st.caption("Choose cleaning operations, review IQR outliers, then apply them to the working dataset.")
    numeric = numeric_columns(df)
    col1, col2 = st.columns(2)
    with col1:
        infer = st.checkbox("Automatically detect numeric/date types", value=True)
        duplicates = st.checkbox("Remove duplicate rows", value=True)
        missing_strategy = st.selectbox(
            "Missing-value strategy",
            ["No change", "Mean", "Median", "Mode", "Constant", "Forward fill", "Drop rows"],
        )
        missing_constant = st.text_input("Constant value", value="Unknown", disabled=missing_strategy != "Constant")
    with col2:
        selected_outliers = st.multiselect(
            "Columns for IQR outlier detection",
            numeric,
            default=numeric[: min(8, len(numeric))],
        )
        remove_outliers = st.checkbox("Remove rows containing selected IQR outliers", value=False)
        if st.button("Apply cleaning operations", type="primary", use_container_width=True):
            result = clean_dataframe(
                df,
                infer_data_types=infer,
                drop_duplicates=duplicates,
                missing_strategy=missing_strategy,
                missing_constant=missing_constant,
                remove_outliers=remove_outliers,
                outlier_columns=selected_outliers,
            )
            st.session_state.dataframe = result.dataframe
            st.session_state.cleaning_log.extend(result.log)
            st.success(f"Cleaning applied. New shape: {result.dataframe.shape[0]:,} × {result.dataframe.shape[1]:,}.")

    st.markdown("#### IQR outlier report")
    outlier_report = iqr_outlier_summary(df, selected_outliers)
    if outlier_report.empty:
        st.info("No numeric columns were selected.")
    else:
        st.dataframe(outlier_report, use_container_width=True, hide_index=True)
    st.markdown("#### Operation history")
    for item in reversed(st.session_state.cleaning_log[-10:]):
        st.write(f"- {item}")


def render_eda(df: pd.DataFrame) -> None:
    st.subheader("Exploratory Data Analysis")
    st.caption("Frequency distributions, group-by aggregations, correlations, and selected relationships.")
    numeric = numeric_columns(df)
    categorical = categorical_columns(df)
    left, right = st.columns(2)
    with left:
        if numeric:
            metric = st.selectbox("Numeric metric", numeric, key="eda_metric")
            st.plotly_chart(
                px.histogram(df, x=metric, nbins=30, marginal="box", template="plotly_white"),
                use_container_width=True,
            )
    with right:
        if categorical:
            category = st.selectbox("Categorical frequency", categorical, key="eda_category")
            frequency = df[category].astype(str).value_counts().rename_axis(category).reset_index(name="count")
            st.dataframe(frequency, use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(frequency, x=category, y="count", template="plotly_white"), use_container_width=True)

    st.markdown("#### Group-by and aggregation")
    if categorical and numeric:
        group_col, value_col, aggregation = st.columns(3)
        with group_col:
            group_column = st.selectbox("Group by", categorical, key="group_column")
        with value_col:
            value_column = st.selectbox("Value", numeric, key="group_value")
        with aggregation:
            operation = st.selectbox("Aggregation", ["mean", "median", "sum", "min", "max", "count"])
        grouped = groupby_aggregate(df, group_column, value_column, operation)
        st.dataframe(grouped, use_container_width=True, hide_index=True)
    else:
        st.info("Group-by needs at least one categorical and one numeric column.")

    st.markdown("#### Correlation analysis")
    if len(numeric) >= 2:
        selected = st.multiselect("Select numeric columns", numeric, default=numeric[: min(10, len(numeric))], key="corr_cols")
        if len(selected) >= 2:
            st.plotly_chart(
                px.imshow(
                    df[selected].corr(numeric_only=True),
                    text_auto=".2f",
                    color_continuous_scale="Tealrose",
                    zmin=-1,
                    zmax=1,
                    aspect="auto",
                    template="plotly_white",
                ),
                use_container_width=True,
            )


def render_visualization(df: pd.DataFrame) -> None:
    st.subheader("Visualization Studio")
    st.caption("Generate and download interactive charts from any selected columns.")
    chart_type = st.selectbox(
        "Chart type",
        ["Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Scatter Plot", "Line Chart", "Correlation Heatmap"],
    )
    numeric = numeric_columns(df)
    all_columns = df.columns.tolist()
    x_column = None
    y_column = None
    color_column = None

    if chart_type == "Correlation Heatmap":
        if len(numeric) < 2:
            st.warning("At least two numeric columns are needed for a heatmap.")
            return
    elif chart_type in {"Histogram", "Bar Chart", "Pie Chart"}:
        if chart_type == "Histogram":
            x_options = numeric or all_columns
        else:
            x_options = low_cardinality_categorical_columns(df) or categorical_columns(df) or all_columns
        x_column = st.selectbox("Column", x_options, key="viz_x_basic")
        if chart_type == "Bar Chart" and numeric:
            y_column = st.selectbox("Optional numeric value (mean by category)", ["Counts"] + numeric, key="viz_y_bar")
            y_column = None if y_column == "Counts" else y_column
        color_options = [column for column in categorical_columns(df) if column != x_column]
        color_column = st.selectbox("Optional color", ["None"] + color_options, key="viz_color_basic")
        color_column = None if color_column == "None" else color_column
    else:
        if chart_type == "Box Plot":
            x_column = st.selectbox("Optional category", ["None"] + categorical_columns(df), key="viz_x_box")
            x_column = None if x_column == "None" else x_column
            y_column = st.selectbox("Numeric column", numeric, key="viz_y_box") if numeric else None
        else:
            if len(numeric) < 2:
                st.warning("At least two numeric columns are needed.")
                return
            x_column = st.selectbox("X column", numeric, key="viz_x_xy")
            y_column = st.selectbox("Y column", [column for column in numeric if column != x_column], key="viz_y_xy")
        color_column = st.selectbox("Optional color", ["None"] + categorical_columns(df), key="viz_color_xy")
        color_column = None if color_column == "None" else color_column

    bins = st.slider("Histogram bins", 5, 100, 30) if chart_type == "Histogram" else 30
    try:
        plot_df, sampled = chart_ready_dataframe(df)
        if sampled:
            st.info(f"Large dataset detected: the chart uses a representative sample of {MAX_CHART_ROWS:,} rows for browser performance.")
        figure = build_chart(plot_df, chart_type, x_column, y_column, color_column, bins)
        st.plotly_chart(figure, use_container_width=True)
        st.session_state.last_chart = figure
        html = figure.to_html(include_plotlyjs="cdn", full_html=True)
        download_button("Download visualization (HTML)", html, "visualization.html", "text/html")
    except Exception as exc:
        st.error(f"Could not create this chart: {exc}")


def render_preprocessing(df: pd.DataFrame) -> None:
    st.subheader("Data Preprocessing")
    st.caption("Configure missing-data handling, label/one-hot encoding, and numeric scaling.")
    missing_strategy = st.selectbox("Missing data handling", ["Median/Mode", "Mean/Mode", "Drop rows"])
    encoding = st.selectbox("Categorical encoding", ["None", "Label Encoding", "One-Hot Encoding"])
    scaling = st.selectbox("Numeric scaling", ["None", "StandardScaler", "MinMaxScaler"])
    if st.button("Run preprocessing", type="primary", use_container_width=True):
        try:
            processed, metadata = build_preprocessed_frame(
                df,
                missing_strategy=missing_strategy,
                encoding=encoding,
                scaling=scaling,
            )
            st.session_state.preprocessed = processed
            st.session_state.preprocess_metadata = metadata
            st.success(f"Preprocessing complete: {processed.shape[0]:,} rows × {processed.shape[1]:,} columns.")
        except Exception as exc:
            st.error(f"Preprocessing failed: {exc}")

    processed = st.session_state.get("preprocessed")
    if isinstance(processed, pd.DataFrame):
        st.dataframe(processed.head(25), use_container_width=True, hide_index=True)
        st.download_button(
            "Download preprocessed CSV",
            processed.to_csv(index=False).encode("utf-8"),
            "preprocessed_dataset.csv",
            "text/csv",
            use_container_width=True,
        )


def render_exports(df: pd.DataFrame) -> None:
    st.subheader("Export & Download")
    st.caption("Download the current working dataset and an analysis/data-quality report.")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    excel_bytes = dataframe_to_excel(df)
    col1, col2 = st.columns(2)
    with col1:
        download_button("Download cleaned CSV", csv_bytes, "cleaned_dataset.csv", "text/csv")
    with col2:
        download_button(
            "Download cleaned Excel",
            excel_bytes,
            "cleaned_dataset.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    report_html = html_report(df, f"Analysis Report - {st.session_state.source_name}")
    report_pdf = pdf_report(df, f"Analysis Report - {st.session_state.source_name}")
    col3, col4, col5 = st.columns(3)
    with col3:
        download_button("Download HTML report", report_html, "analysis_report.html", "text/html")
    with col4:
        download_button("Download PDF report", report_pdf, "analysis_report.pdf", "application/pdf")
    with col5:
        download_button(
            "Download data quality JSON",
            pd.Series(quality_report(df)).to_json(indent=2).encode("utf-8"),
            "data_quality_report.json",
            "application/json",
        )


def main() -> None:
    init_state()

    with st.sidebar:
        st.markdown("## Data source")
        st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"], key="uploaded_file")
    apply_uploaded_file()
    current = st.session_state.dataframe
    if current is None:
        st.info("Upload a CSV or Excel file in the sidebar to start. No sample dataset is loaded automatically.")
        return
    filtered = filtered_dataframe(current)
    with st.sidebar:
        st.markdown(f"**Current file:** `{st.session_state.source_name}`")
        st.markdown(f"**Filtered rows:** `{len(filtered):,}` / `{len(current):,}` working rows")
        original = st.session_state.get("original_dataframe")
        if isinstance(original, pd.DataFrame):
            st.caption(f"Original file: {len(original):,} rows × {len(original.columns):,} columns")
        st.caption("Filters apply to all rows in the working dataset. Cleaning is applied to the full working dataset, not only filtered rows.")
        if st.button("Reset to uploaded data", use_container_width=True):
            original = st.session_state.get("original_dataframe")
            if isinstance(original, pd.DataFrame):
                st.session_state.dataframe = infer_types(original.copy(deep=True))
                st.session_state.cleaning_log = ["Working data reset to the original uploaded file."]
                st.session_state.pop("preprocessed", None)
                st.session_state.filter_version = st.session_state.get("filter_version", 0) + 1
                st.rerun()
    if filtered.empty:
        st.warning("No rows match the current filters. Adjust or clear the filters. You can still open Data Cleaning to work on the full dataset.")

    render_header(filtered if not filtered.empty else current)
    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Data Explorer",
            "Data Cleaning",
            "Exploratory Data Analysis",
            "Visualization",
            "Data Preprocessing",
            "Export & Download",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    if page == "Data Cleaning":
        # Cleaning always targets the complete working dataset, regardless of active filters.
        render_cleaning(current)
    elif filtered.empty:
        st.warning("There are no matching rows to display on this page. Clear or adjust the filters.")
    elif page == "Dashboard":
        render_dashboard(filtered)
    elif page == "Data Explorer":
        render_explorer(filtered)
    elif page == "Exploratory Data Analysis":
        render_eda(filtered)
    elif page == "Visualization":
        render_visualization(filtered)
    elif page == "Data Preprocessing":
        render_preprocessing(filtered)
    else:
        render_exports(filtered)


if __name__ == "__main__":
    main()
