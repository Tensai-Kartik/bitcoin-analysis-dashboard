import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import get_project_root, load_processed_data
from utils.model_utils import load_btc_forecast_data
from utils.visualization import (
    has_fear_greed_data,
    plot_btc_price_forecast,
    plot_correlation_matrix,
    plot_execution_price_and_size,
    plot_fear_greed_timeseries,
    plot_profitability_counts,
)


def main():
    root = get_project_root()
    outputs_dir = os.path.join(root, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    df = load_processed_data()

    fig_prof = plot_profitability_counts(df)
    fig_prof.write_image(os.path.join(outputs_dir, "profitability_counts.png"), width=1000, height=600)

    fig_corr = plot_correlation_matrix(df)
    fig_corr.write_image(os.path.join(outputs_dir, "correlation_matrix.png"), width=1100, height=750)

    if has_fear_greed_data(df):
        fig_fg = plot_fear_greed_timeseries(df)
        fig_fg.write_image(os.path.join(outputs_dir, "fear_greed_timeseries.png"), width=1100, height=600)
    else:
        print("Skipping fear_greed_timeseries.png: no Fear & Greed Index column in dataset.")

    fig_btc = plot_execution_price_and_size(df, coin="BTC")
    fig_btc.write_image(os.path.join(outputs_dir, "btc_execution_price_and_size.png"), width=1100, height=700)

    forecast_df = load_btc_forecast_data()
    if forecast_df is not None and not forecast_df.empty:
        fig_fc = plot_btc_price_forecast(forecast_df)
        fig_fc.write_image(os.path.join(outputs_dir, "btc_price_forecast.png"), width=1100, height=600)

    print("Generated updated static charts in outputs/")


if __name__ == "__main__":
    main()
