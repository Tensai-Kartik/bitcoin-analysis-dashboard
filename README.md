# Bitcoin Analysis Dashboard

## Overview
The Bitcoin Analysis Dashboard is an end-to-end Python analytics, machine learning, and Streamlit visualization application built on Hyperliquid DEX multi-coin trade execution data (`211,224` trade records across `32` accounts from `2023-05-01` to `2025-05-01`, including `26,064` BTC trades). It provides:
1. **Trade Profitability Classification (`XGBClassifier`)** predicting the existing `Profitability` target without target or identifier leakage using chronological validation.
2. **Bitcoin 1-Day-Ahead Price Prediction (`XGBRegressor`)**, implemented as a separate regression pipeline on daily BTC trade bars and compared honestly against Persistence and Ridge baselines.
3. **Interactive Streamlit Dashboard** with cached data and pre-trained model loading, interactive Plotly visualizations, and full model evaluation reporting.

## Features
- **Profitability Tab** – Displays actual trade counts (`0` vs `1`) and percentages for the `Profitability` column.
- **Market Activity & Sentiment Tab** – Explicitly checks for Fear & Greed sentiment columns; when absent from the dataset, clearly reports that sentiment analysis cannot be performed and visualizes `Execution Price` and daily `Size Tokens` volume instead.
- **Correlation Tab** – Correlation heatmap across valid numeric market and trade features (excluding identifier columns `Order ID`, `Trade ID`, and coarse `Timestamp`).
- **Interactive Chart Tab** – Coin-filterable (defaulting to `BTC`) interactive time-series chart of `Execution Price` and causal moving averages (`MA_7`, `MA_14`, `MA_30`) using properly parsed `Timestamp IST` (`DD-MM-YYYY HH:MM`) timestamps.
- **Evaluation Report & Forecast Section** – Displays cached `outputs/model_report.txt`, structured metrics from `outputs/evaluation_summary.json`, and an unseen test-set BTC 1-day-ahead price forecast chart (`Actual` vs `XGBoost` vs `Persistence`).

## Technologies
- **Dashboard & UI:** Streamlit, Plotly
- **Data Processing & Feature Engineering:** Pandas, NumPy
- **Machine Learning & Explainability:** XGBoost (`XGBClassifier`, `XGBRegressor`), Scikit-learn (`TimeSeriesSplit`, `ColumnTransformer`, `OneHotEncoder`, `LogisticRegression`, `Ridge`, `DummyClassifier`), SHAP, Joblib
- **Static Visualization & Testing:** Matplotlib, Seaborn, Kaleido, Pytest

## Project Structure
```text
bitcoin-analysis-dashboard/
├── app.py                              # Streamlit dashboard (cached data & pre-trained models)
├── requirements.txt                    # Project dependencies
├── README.md                           # Project documentation
├── csv_files/
│   ├── processed_data.csv              # Chronologically sorted trade dataset with causal MA_7/14/30
│   └── processed_data_backup.csv       # Untouched backup of original 17-column processed_data.csv
├── dashboards/
│   ├── components.py                   # Metric card helper
│   └── plotly_interactive.py           # Interactive coin-filtered price & MA Plotly chart
├── utils/
│   ├── data_loader.py                  # Dataset loader
│   ├── feature_engineering.py          # Timestamp parser, causal MAs, classification & BTC daily features
│   ├── model_utils.py                  # Loads saved .joblib models, JSON summary, and model_report.txt
│   └── visualization.py                # Plotly charts (profitability, correlation, market activity, forecast)
├── scripts/
│   ├── train_and_evaluate.py           # Reproducible training, tuning, evaluation, SHAP & report generation
│   ├── generate_outputs.py             # Generates static PNG charts in outputs/
│   └── generate_experiments.py         # Runs TimeSeriesSplit CV experiments
├── outputs/
│   ├── model_report.txt                # Full evaluation report
│   ├── evaluation_summary.json         # Structured evaluation metrics and metadata
│   ├── profitability_xgb_model.joblib  # Saved leak-free XGBClassifier pipeline
│   ├── btc_price_xgb_model.joblib      # Saved 1-day BTC XGBRegressor model
│   ├── btc_price_test_predictions.csv  # Unseen test-set BTC predictions vs baselines
│   ├── profitability_counts.png
│   ├── correlation_matrix.png
│   ├── btc_execution_price_and_size.png
│   ├── btc_price_forecast.png
│   ├── shap_summary.png
│   └── shap_dependence.png
├── notebooks/                          # Original exploratory Jupyter notebooks
└── extras/
    ├── ci_cd/                          # pytest.ini and GitHub Actions workflow
    ├── experiments/                    # CV results & pickled model artifacts
    └── unit_tests/                     # Automated unit tests
```

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Tensai-Kartik/bitcoin-analysis-dashboard.git
   cd bitcoin-analysis-dashboard
   ```
2. Create and activate a Python 3.12 virtual environment:
   ```bash
   python -m venv .venv_py312
   # Windows PowerShell:
   .\.venv_py312\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv_py312/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Execution Instructions
1. Train and evaluate both legacy/reference models, update `csv_files/processed_data.csv` with causal moving averages, and generate reports/SHAP plots:
   ```bash
   .\.venv_py312\Scripts\python.exe scripts\train_and_evaluate.py
   ```
2. Run the separate validated completed-trade cycle & walk-forward BTC audit pipeline:
   ```bash
   .\.venv_py312\Scripts\python.exe scripts\train_validated_pipelines.py
   ```
3. Regenerate static output charts in `outputs/`:
   ```bash
   .\.venv_py312\Scripts\python.exe scripts\generate_outputs.py
   ```
3. Run unit tests:
   ```bash
   .\.venv_py312\Scripts\pytest.exe -c extras\ci_cd\pytest.ini -v
   ```
4. Launch the Streamlit dashboard (loads persisted models and precomputed reports without retraining):
   ```bash
   .\.venv_py312\Scripts\streamlit.exe run app.py
   ```
   Open `http://localhost:8501` in your browser.

## Dataset Requirements
`csv_files/processed_data.csv` contains 211,224 trade execution rows with core columns:
- `Account`, `Coin`, `Execution Price`, `Size Tokens`, `Size USD`, `Side`, `Timestamp IST` (`DD-MM-YYYY HH:MM`), `Start Position`, `Direction`, `Close` (Closed PnL), `Transaction Hash`, `Order ID`, `Crossed`, `Fee`, `Trade ID`, `Timestamp`, `Profitability`, plus causal `MA_7`, `MA_14`, `MA_30` on `Execution Price`.
- Note: No `Date` or `FearGreedIndex` column is present in `processed_data.csv`.

## Model Methodology & Evaluation Metrics

### 1. Trade Profitability Classification (`XGBClassifier`)
- **Target:** Existing `Profitability` binary column (`0`: 158,955; `1`: 52,269).
- **Split & Tuning:** Strict chronological 80/20 split (`train = 168,979` from `2023-05-01` to `2025-04-09`; `test = 42,245` from `2025-04-09` to `2025-05-01`). Tuned with 3-fold `TimeSeriesSplit` CV on the training split using `scale_pos_weight=2.25` to handle class imbalance.
- **Leakage Removal:** Excludes `Close` (Closed PnL from which `Profitability` was originally derived), `Account`, `Transaction Hash`, `Order ID`, `Trade ID`, raw `Timestamp IST`, and coarse `Timestamp`.
- **Unseen Chronological Test Results:**
  - **XGBClassifier (Leak-Free):** Accuracy `0.7931`, Precision `0.5534`, Recall `0.8267`, **F1 Score `0.6630`**, ROC-AUC `0.8884` (Train Acc `0.8145`, Train F1 `0.7064`)
  - **Logistic Regression Baseline:** Accuracy `0.8024`, Precision `0.6133`, Recall `0.5343`, F1 Score `0.5711`, ROC-AUC `0.8725`
  - **Majority Class Baseline:** Accuracy `0.7538`, Precision `0.0000`, Recall `0.0000`, F1 Score `0.0000`
  - *(Legacy Audit: Reproducing the original notebook with `Close` PnL and random 80/20 split yields Accuracy `0.848`, Precision `0.709`, Recall `0.655`, F1 `0.681`, confirming the prior `0.848 / 0.709 / 0.653 / 0.680` numbers resulted from target leakage.)*

### 2. Bitcoin 1-Day-Ahead Price Prediction (`XGBRegressor`)
- **Target & Horizon:** Next-calendar-day BTC closing `Execution Price` (`1 day ahead`), built from consecutive 1-day BTC trade bars (`242` consecutive pairs: `train = 193` from `2024-01-06` to `2025-03-10`; `test = 49` from `2025-03-11` to `2025-04-30`).
- **Methodology:** Predicts 1-day return from causal price/volatility/volume features and reconstructs next-day price (`Price[t] * (1 + r_hat)`), tuned via 3-fold `TimeSeriesSplit` on training data.
- **Unseen Chronological Test Results (`test_size = 49`):**
  - **XGBRegressor (Return-Based):** RMSE `\$2,188.22`, MAE `\$1,675.15`, R² `0.7488`
  - **Persistence Baseline (`y_hat[t+1] = Price[t]`):** RMSE `\$2,212.90`, MAE `\$1,644.61`, R² `0.7431`
  - **Ridge Regression Baseline:** RMSE `\$2,302.16`, MAE `\$1,701.62`, R² `0.7219`

## Limitations
- `Close` in this dataset represents trade-level Closed PnL (always `0.0` on opening/buy trades), not asset closing price, and `Profitability` was originally generated row-wise as `(Close > Close.shift(1))`.
- The BTC subset comes from 32 Hyperliquid trader accounts (`286` active days over `514` calendar days, with multi-day gaps), so daily prices are sparse trader execution prices rather than continuous market-wide OHLCV candles.
- Short-horizon BTC price movement closely tracks a random walk (`Persistence` baseline), and production forecasting requires continuous OHLCV candles, order-book depth, funding rates, open interest, and external sentiment (e.g., actual Fear & Greed Index).
