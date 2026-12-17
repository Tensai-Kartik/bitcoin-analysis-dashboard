import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from dashboards.plotly_interactive import interactive_price_chart
from utils.data_loader import get_project_root, load_processed_data
from utils.feature_engineering import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_NUMERIC_FEATURES,
    LEAKAGE_AND_ID_COLS,
    VALIDATED_ENTRY_CATEGORICAL_FEATURES,
    VALIDATED_ENTRY_NUMERIC_FEATURES,
    add_moving_averages,
    build_btc_daily_dataset,
    build_classification_features,
    compute_execution_fee_usd,
    parse_timestamps,
    reconstruct_completed_trade_cycles,
)
from utils.model_utils import load_btc_forecast_data
from utils.visualization import (
    EXCLUDED_CORR_COLS,
    has_fear_greed_data,
    plot_btc_price_forecast,
    plot_correlation_matrix,
    plot_execution_price_and_size,
    plot_fear_greed_timeseries,
    plot_profitability_counts,
)


def test_load_processed_data_and_backup_integrity():
    df = load_processed_data()
    assert not df.empty
    assert df.shape == (211224, 20)
    for col in ("Execution Price", "Size Tokens", "Timestamp IST", "Profitability", "MA_7", "MA_14", "MA_30"):
        assert col in df.columns

    backup_path = os.path.join(get_project_root(), "csv_files", "processed_data_backup.csv")
    assert os.path.isfile(backup_path)
    h = hashlib.sha256()
    with open(backup_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    assert h.hexdigest() == "6e4492bc0f94bdaf02898a1a479fe39342d4080294ec1f57d19dad87f28a4d2b"


def test_parse_timestamps_no_nat():
    df = load_processed_data()
    parsed = parse_timestamps(df)
    assert parsed.isna().sum() == 0
    assert parsed.is_monotonic_increasing


def test_rolling_ma_causality():
    synthetic = pd.DataFrame(
        {
            "Coin": ["BTC", "BTC", "BTC", "ETH"],
            "Timestamp IST": ["01-01-2025 00:00", "01-01-2025 00:01", "01-01-2025 00:02", "01-01-2025 00:00"],
            "Execution Price": [100.0, 200.0, 300.0, 9999.0],
        }
    )
    out = add_moving_averages(synthetic, windows=(7,))
    btc_out = out[out["Coin"] == "BTC"].reset_index(drop=True)
    eth_out = out[out["Coin"] == "ETH"].reset_index(drop=True)
    assert btc_out.loc[0, "MA_7"] == pytest.approx(100.0)
    assert btc_out.loc[1, "MA_7"] == pytest.approx(150.0)
    assert btc_out.loc[2, "MA_7"] == pytest.approx(200.0)
    assert eth_out.loc[0, "MA_7"] == pytest.approx(9999.0)


def test_fee_accounting_and_partial_close_cycle_reconstruction():
    # Synthetic multi-fill cycle: open long 2.0 BTC (2 fills), partial close 1.0, final close 1.0 + Spot Buy token fee
    synthetic = pd.DataFrame(
        [
            {"Account": "A1", "Coin": "BTC", "Execution Price": 100.0, "Size Tokens": 1.0, "Size USD": 100.0, "Side": "BUY", "Timestamp IST": "01-01-2025 10:00", "Start Position": 0.0, "Direction": "Open Long", "Close": 0.0, "Order ID": 1, "Crossed": True, "Fee": 0.05},
            {"Account": "A1", "Coin": "BTC", "Execution Price": 100.0, "Size Tokens": 1.0, "Size USD": 100.0, "Side": "BUY", "Timestamp IST": "01-01-2025 10:00", "Start Position": 1.0, "Direction": "Open Long", "Close": 0.0, "Order ID": 1, "Crossed": True, "Fee": 0.05},
            {"Account": "A1", "Coin": "BTC", "Execution Price": 110.0, "Size Tokens": 1.0, "Size USD": 110.0, "Side": "SELL", "Timestamp IST": "01-01-2025 11:00", "Start Position": 2.0, "Direction": "Close Long", "Close": 10.0, "Order ID": 2, "Crossed": True, "Fee": 0.05},
            {"Account": "A1", "Coin": "BTC", "Execution Price": 110.0, "Size Tokens": 1.0, "Size USD": 110.0, "Side": "SELL", "Timestamp IST": "01-01-2025 12:00", "Start Position": 1.0, "Direction": "Close Long", "Close": 10.0, "Order ID": 3, "Crossed": False, "Fee": -0.02},
            # Spot Buy (Fee in tokens) + Spot Sell (Fee in USD)
            {"Account": "A1", "Coin": "@107", "Execution Price": 10.0, "Size Tokens": 10.0, "Size USD": 100.0, "Side": "BUY", "Timestamp IST": "02-01-2025 10:00", "Start Position": 0.0, "Direction": "Buy", "Close": 0.0, "Order ID": 4, "Crossed": True, "Fee": 0.1},
            {"Account": "A1", "Coin": "@107", "Execution Price": 12.0, "Size Tokens": 9.9, "Size USD": 118.8, "Side": "SELL", "Timestamp IST": "02-01-2025 11:00", "Start Position": 9.9, "Direction": "Sell", "Close": 19.8, "Order ID": 5, "Crossed": True, "Fee": 0.04},
        ]
    )
    fees_usd = compute_execution_fee_usd(synthetic)
    assert fees_usd[4] == pytest.approx(1.0)  # 0.1 token * $10
    assert fees_usd[3] == pytest.approx(-0.02)  # maker rebate preserved

    cycles, audit = reconstruct_completed_trade_cycles(synthetic)
    assert len(cycles) == 2
    assert audit["clean_cycle_fills"] == 6
    btc_cycle = cycles[cycles["Coin"] == "BTC"].iloc[0]
    assert btc_cycle["init_order_fills"] == 2
    assert btc_cycle["gross_pnl"] == pytest.approx(20.0)
    assert btc_cycle["total_fee_usd"] == pytest.approx(0.13)
    assert btc_cycle["net_pnl"] == pytest.approx(19.87)
    assert btc_cycle["Net_Profitable"] == 1

    spot_cycle = cycles[cycles["Coin"] == "@107"].iloc[0]
    assert spot_cycle["total_fee_usd"] == pytest.approx(1.04)
    assert spot_cycle["net_pnl"] == pytest.approx(18.76)


def test_classification_features_exclude_leakage():
    df = load_processed_data().head(500)
    eng, _ = build_classification_features(df)
    assert "price_return_1" in eng.columns
    assert "rolling_vol_7" in eng.columns
    for leak_col in LEAKAGE_AND_ID_COLS:
        assert leak_col not in CLASSIFICATION_NUMERIC_FEATURES
        assert leak_col not in CLASSIFICATION_CATEGORICAL_FEATURES
        assert leak_col not in VALIDATED_ENTRY_NUMERIC_FEATURES
        assert leak_col not in VALIDATED_ENTRY_CATEGORICAL_FEATURES


def test_btc_daily_dataset_and_forecast_alignment():
    df = load_processed_data()
    daily = build_btc_daily_dataset(df, coin="BTC")
    assert not daily.empty
    assert (daily["gap_days"] == 1).all()
    assert "target_next_close" in daily.columns

    forecast_df = load_btc_forecast_data()
    assert len(forecast_df) == 49
    assert (forecast_df["Persistence_Baseline_USD"] == forecast_df["Current_Close_USD"]).all()
    assert forecast_df["Date"].is_monotonic_increasing


def test_visualizations_and_edge_cases():
    df = load_processed_data().head(5000)
    fig_prof = plot_profitability_counts(df)
    assert len(fig_prof.data) > 0
    assert "%" in fig_prof.data[0].text[0]

    df_with_const = df.copy()
    df_with_const["constant_col"] = 1.0
    df_with_const["mostly_nan"] = np.nan
    fig_corr = plot_correlation_matrix(df_with_const)
    assert len(fig_corr.data) > 0
    corr_x = list(fig_corr.data[0].x)
    for excluded in EXCLUDED_CORR_COLS:
        assert excluded not in corr_x
    assert "constant_col" not in corr_x
    assert "mostly_nan" not in corr_x

    assert len(plot_execution_price_and_size(df, coin="BTC").data) == 2
    assert len(interactive_price_chart(df, coin="BTC").data) >= 1

    forecast_df = load_btc_forecast_data()
    fig_fc = plot_btc_price_forecast(forecast_df)
    assert len(fig_fc.data) == 3

    if not has_fear_greed_data(df):
        with pytest.raises(ValueError, match="Fear & Greed"):
            plot_fear_greed_timeseries(df)
