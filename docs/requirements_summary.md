# Assignment requirements implemented

The supplied PDF describes an **Automated Data Analysis & Visualization Platform**. The app in this project implements the requested core workflow:

- CSV and Excel upload with automatic data-type detection.
- Dataset dimensions, column names/types, first/last rows, numeric/categorical columns, and descriptive statistics.
- Missing-value detection and configurable strategies: mean, median, mode, constant, forward fill, and row removal.
- Duplicate detection/removal.
- IQR outlier detection with an optional row-removal action.
- Exploratory analysis: descriptive statistics, frequency distributions, group-by aggregations, correlations, and relationships.
- Dynamic Histogram, Bar, Pie, Box, Scatter, Line, and Correlation Heatmap charts.
- Configurable preprocessing: missing-data handling, Label Encoding, One-Hot Encoding, StandardScaler, and MinMaxScaler.
- Dashboard, Data Explorer, Data Cleaning, EDA, Visualization, Data Preprocessing, and Export pages.
- CSV/Excel data export, interactive chart HTML export, HTML/PDF analysis reports, and JSON data-quality reports.
- Advanced categorical filtering.
- Modular source code and automated tests.

The application opens in an empty state and supports uploading any CSV or Excel dataset without source-code modifications. The course dataset (`StackOverflow_Developer_Survey_2026_Dataset.xlsx`) is included under `data/` for reference and testing.
