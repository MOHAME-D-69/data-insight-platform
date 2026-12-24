# Data Insight Platform

A Streamlit application for uploading, exploring, cleaning, analyzing, visualizing, preprocessing, and exporting CSV and Excel datasets. The application does not load a bundled sample automatically.

## Features

- Upload CSV, XLSX, or XLS files; the uploaded file is the active data source.
- Preserve the original uploaded dataframe separately from the working dataframe.
- Compare original row/missing-cell counts with the current working dataset.
- Reset working data to the uploaded source at any time.
- Inspect shape, column types, missing values, first/last rows, and descriptive statistics.
- Filter any selected column; filters are combined and run against the complete working dataframe, not a sample.
- Clean missing values, duplicates, and IQR outliers. Cleaning applies to the full working dataframe, independent of sidebar filters.
- Run EDA, group-by aggregations, correlations, and interactive charts.
- Charts use the complete filtered dataframe; no random row sampling is performed.
- Apply Label Encoding, One-Hot Encoding, StandardScaler, or MinMaxScaler.
- Export filtered results as CSV/Excel and generate HTML/PDF/JSON reports.

## Quick start (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run the executable directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Tests

```powershell
python -m pytest -q
```

The app opens in an empty state. Upload a CSV or Excel file from the sidebar to begin. Type inference is conservative and does not convert populated text values into missing values.
