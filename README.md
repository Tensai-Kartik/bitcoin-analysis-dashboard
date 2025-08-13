## Bitcoin Analysis Dashboard
## Overview
The Bitcoin Analysis Dashboard is a data visualization and analytics tool built with Streamlit, Pandas, and Plotly. It processes historical and real-time Bitcoin market data to provide insights into profitability, sentiment, correlation, and price trends. The dashboard integrates with preprocessed datasets and model reports to assist in data-driven decision-making.

## Features
Profitability Analysis – Visualizes profitable vs. non-profitable trades.
Fear & Greed Index Trend – Displays sentiment changes over time.
Correlation Matrix – Shows relationships between key market indicators.
Interactive Price Chart – Allows zooming, panning, and data inspection.
Model Report Viewer – Displays model performance summary.
Model Details Section – Lists the model configuration, data sources, and features used.

## Tech Stack
Frontend & Dashboard: Streamlit, Plotly
Data Processing: Pandas, NumPy
Visualization: Matplotlib, Seaborn, Plotly Express
Machine Learning Model: Random Forest Regressor (example)
Data Sources: CoinGecko API, Binance data

## Installation
1) Clone the repository:
git clone https://github.com/Tensai-Kartik/bitcoin-analysis-dashboard.git
cd bitcoin-analysis-dashboard
2) Create and activate a virtual environment:
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
.venv\Scripts\activate     # Windows
3) Install dependencies:
pip install -r requirements.txt

## Usage
1) Ensure the processed CSV file is available in:
csv_files/processed_data.csv
2) Run the Notebooks
3) Run the Streamlit app:
streamlit run app.py
Access the dashboard in your browser:
http://localhost:8501

## Data Requirements
The processed dataset should include the following key columns:
Execution Price – Trade execution price
Size Tokens – Trade size in tokens
Fear & Greed Index – Sentiment score
Date – Timestamps for each record

## Model Report
The file outputs/model_report.txt should contain the latest model performance metrics. This will be automatically displayed in the dashboard under Model Report.

## Author
Kartik Sharma