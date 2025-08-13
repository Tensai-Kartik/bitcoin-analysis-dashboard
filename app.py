import os
import pandas as pd
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
import streamlit as st
from utils.visualization import plot_profitability_counts, plot_fear_greed_timeseries, plot_correlation_matrix
from dashboards.plotly_interactive import interactive_price_chart
from utils.model_utils import load_model_report

st.set_page_config(page_title="Bitcoin Analysis Dashboard", layout="wide")
st.title("Bitcoin Analysis Dashboard")

@st.cache_data
def load_processed():
    base_dir = os.path.dirname(os.path.abspath(__file__)) 
    csv_path = os.path.join(base_dir, "csv_files", "processed_data.csv")
    if not os.path.exists(csv_path):
        st.error(f"CSV file not found at: {csv_path}")
        st.stop()
    df = pd.read_csv(csv_path)
    return df

data = load_processed()

st.subheader("Loaded Data Preview")
st.write("**Shape:**", data.shape)
st.dataframe(data.head(20))

tab1, tab2, tab3, tab4 = st.tabs(["Profitability", "Fear & Greed", "Correlation", "Interactive Chart"])

with tab1:
    try:
        st.plotly_chart(plot_profitability_counts(data), use_container_width=True)
    except Exception as e:
        st.error(f"Could not render profitability plot: {e}")

with tab2:
    try:
        st.plotly_chart(plot_fear_greed_timeseries(data), use_container_width=True)
    except Exception as e:
        st.error(f"Could not render timeseries: {e}")

with tab3:
    try:
        st.plotly_chart(plot_correlation_matrix(data), use_container_width=True)
    except Exception as e:
        st.error(f"Could not render correlation matrix: {e}")

with tab4:
    try:
        st.plotly_chart(interactive_price_chart(data), use_container_width=True)
    except Exception as e:
        st.error(f"Could not render interactive chart: {e}")

report_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs", "model_report.txt"))
if os.path.exists(report_path):
    st.subheader("Model Report")
    st.text(load_model_report())

st.markdown("---")
st.subheader(" Model Details")
model_details = {
    "Model Name": "Bitcoin Sentiment Forecast v1.0",
    "Algorithm": "Random Forest Regressor",
    "Training Data Range": "2020-01-01 to 2025-08-01",
    "Features Used": "Fear & Greed Index, Execution Price, Size Tokens, Market Volume",
    "Last Updated": "2025-08-11",
    "Data Source": "CoinGecko API + Binance Data",
    "Author": "Kartik Sharma"
}
st.table(pd.DataFrame(list(model_details.items()), columns=["Attribute", "Value"]))
