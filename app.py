import os
import sys
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dashboards.components import card
from dashboards.plotly_interactive import interactive_price_chart
from utils.feature_engineering import parse_timestamps
from utils.model_utils import (
    load_btc_forecast_data,
    load_evaluation_summary,
    load_model_report,
    load_saved_model,
    load_validated_evaluation_summary,
    load_validated_model_report,
)
from utils.visualization import (
    has_fear_greed_data,
    plot_btc_price_forecast,
    plot_correlation_matrix,
    plot_execution_price_and_size,
    plot_fear_greed_timeseries,
    plot_profitability_counts,
)

st.set_page_config(
    page_title="Bitcoin Analysis Dashboard",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _stretch_kwargs():
    ver = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
    return {"width": "stretch"} if ver >= (1, 48) else {"use_container_width": True}


STRETCH = _stretch_kwargs()

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    .dashboard-subtitle {
        color: #94A3B8;
        font-size: 0.96rem;
        margin-top: -0.5rem;
        margin-bottom: 1.2rem;
    }
    .kpi-card {
        background: linear-gradient(145deg, #131A2A, #0F172A);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        min-height: 98px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .kpi-label {
        color: #94A3B8;
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 1.38rem;
        font-weight: 700;
        line-height: 1.25;
        white-space: normal;
        word-break: keep-all;
    }
    .kpi-sub {
        color: #64748B;
        font-size: 0.76rem;
        margin-top: 0.25rem;
    }
    .section-card {
        background-color: rgba(19, 26, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .section-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        margin-bottom: 0.45rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 1rem;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Bitcoin Analysis Dashboard")
st.markdown(
    '<div class="dashboard-subtitle">'
    "Hyperliquid DEX trade analytics, causal feature exploration, and verified XGBoost classification & 1-day BTC regression evaluation."
    "</div>",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading trade dataset...")
def load_processed():
    csv_path = os.path.join(BASE_DIR, "csv_files", "processed_data.csv")
    if not os.path.exists(csv_path):
        st.error(f"CSV file not found at: {csv_path}")
        st.stop()
    df = pd.read_csv(csv_path)
    if df.empty:
        st.warning("Loaded dataset is empty.")
        st.stop()
    return df


@st.cache_data
def get_parsed_summary(df):
    dt = parse_timestamps(df)
    invalid_ts = int(dt.isna().sum())
    valid_dt = dt.dropna()
    date_range = (
        f"{valid_dt.min().strftime('%Y-%m-%d')} to {valid_dt.max().strftime('%Y-%m-%d')}"
        if not valid_dt.empty
        else "Unavailable"
    )
    if "Coin" in df.columns:
        invalid_coins = int(df["Coin"].isna().sum())
        assets = sorted(df["Coin"].dropna().astype(str).unique().tolist())
        btc_count = int((df["Coin"] == "BTC").sum())
    else:
        invalid_coins = len(df)
        assets = []
        btc_count = 0
    return {
        "date_range": date_range,
        "assets": assets,
        "unique_assets": len(assets),
        "btc_count": btc_count,
        "invalid_ts": invalid_ts,
        "invalid_coins": invalid_coins,
    }


@st.cache_data
def get_evaluation_artifacts():
    summary = load_evaluation_summary()
    report_path = os.path.join(BASE_DIR, "outputs", "model_report.txt")
    report_text = load_model_report(report_path) if os.path.exists(report_path) else None
    forecast_df = load_btc_forecast_data()
    val_summary = load_validated_evaluation_summary()
    val_report = load_validated_model_report()
    return summary, report_text, forecast_df, val_summary, val_report


@st.cache_resource
def get_persisted_models():
    models = {}
    for key, fname in (
        ("classifier", "profitability_xgb_model.joblib"),
        ("regressor", "btc_price_xgb_model.joblib"),
        ("validated_classifier", "validated_trade_clf_model.joblib"),
    ):
        model_path = os.path.join(BASE_DIR, "outputs", fname)
        if os.path.exists(model_path):
            models[key] = load_saved_model(fname)
    return models


data = load_processed()
summary_stats = get_parsed_summary(data)
available_assets = summary_stats["assets"]
date_range_str = summary_stats["date_range"]
eval_summary, report_text, btc_forecast_df, val_eval_summary, val_report_text = get_evaluation_artifacts()
persisted_models = get_persisted_models()

col1, col2, col3, col4 = st.columns([1.0, 1.0, 0.95, 1.45])
with col1:
    card("Total Trade Records", f"{len(data):,}", "All executed fills")
with col2:
    card("BTC Trade Records", f"{summary_stats['btc_count']:,}", "Coin == 'BTC'")
with col3:
    card("Unique Assets", f"{summary_stats['unique_assets']:,}", "Perp tickers & spot IDs")
with col4:
    card("Date Coverage (IST)", date_range_str, "Parsed DD-MM-YYYY HH:MM")

if summary_stats["invalid_ts"] > 0 or summary_stats["invalid_coins"] > 0:
    st.warning(
        f"Data validation check: {summary_stats['invalid_ts']:,} unparsed timestamps, "
        f"{summary_stats['invalid_coins']:,} missing asset identifiers."
    )

with st.expander("Loaded Data Preview (First 20 Rows)", expanded=False):
    st.caption(f"Shape: {data.shape[0]:,} rows × {data.shape[1]} columns")
    st.dataframe(data.head(20), **STRETCH)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Profitability", "Market Activity & Sentiment", "Correlation", "Interactive Chart"]
)

with tab1:
    st.warning(
        "**Target Definition Notice:** In this dataset, `Profitability` is a pre-existing binary label "
        "originally derived from historical row-wise Closed PnL (`Close > Close.shift(1)`). Because "
        "opening trades carry `Close = 0.0`, this column does not necessarily represent true net trade profitability."
    )
    try:
        fig_prof = plot_profitability_counts(data)
        st.plotly_chart(fig_prof, **STRETCH)
    except Exception as e:
        st.error(f"Could not render profitability plot: {e}")

with tab2:
    if has_fear_greed_data(data):
        try:
            st.plotly_chart(plot_fear_greed_timeseries(data), **STRETCH)
        except Exception as e:
            st.error(f"Could not render Fear & Greed timeseries: {e}")
    else:
        st.info(
            "**No Verified Sentiment Dataset Available:** Sentiment analysis cannot be performed because "
            "neither `csv_files/fear_greed_index.csv` nor a Fear & Greed Index column exists in `processed_data.csv`. "
            "Below is actual observed market activity (`Execution Price` and `Size Tokens`), never mislabelled as sentiment."
        )
        default_act = "BTC" if "BTC" in available_assets else (available_assets[0] if available_assets else None)
        if available_assets:
            sel_col, info_col = st.columns([1.2, 2.8])
            with sel_col:
                selected_activity_asset = st.selectbox(
                    "Select Asset",
                    options=available_assets,
                    index=available_assets.index(default_act),
                    key="activity_coin_select",
                )
            with info_col:
                asset_rows = int((data["Coin"] == selected_activity_asset).sum())
                st.caption(f"Showing **{asset_rows:,}** trade executions for **{selected_activity_asset}**.")
        else:
            selected_activity_asset = None

        try:
            st.plotly_chart(
                plot_execution_price_and_size(data, coin=selected_activity_asset),
                **STRETCH,
            )
        except Exception as e:
            st.warning(f"Could not render Execution Price & Size Tokens chart: {e}")

with tab3:
    try:
        st.plotly_chart(plot_correlation_matrix(data), **STRETCH)
        st.caption(
            "Pearson linear correlation across valid numeric market and trade features "
            "(identifier columns `Order ID`, `Trade ID`, and coarse `Timestamp` are excluded). "
            "Correlation measures linear association only and does not imply causation."
        )
    except Exception as e:
        st.error(f"Could not render correlation matrix: {e}")

with tab4:
    default_chart_asset = "BTC" if "BTC" in available_assets else (available_assets[0] if available_assets else None)
    if available_assets:
        ctrl1, ctrl2 = st.columns([1.2, 2.8])
        with ctrl1:
            selected_asset = st.selectbox(
                "Select Asset",
                options=available_assets,
                index=available_assets.index(default_chart_asset),
                key="interactive_coin_select",
            )
        with ctrl2:
            asset_fills = int((data["Coin"] == selected_asset).sum())
            st.caption(
                f"Chronological **Execution Price** and causal per-asset rolling averages (`MA_7`, `MA_14`, `MA_30`) "
                f"for **{selected_asset}** ({asset_fills:,} fills). Use the range slider below the chart to zoom."
            )
    else:
        selected_asset = None

    try:
        st.plotly_chart(
            interactive_price_chart(data, coin=selected_asset),
            **STRETCH,
        )
    except Exception as e:
        st.warning(f"Could not render interactive chart: {e}")

st.markdown("---")
st.subheader("Model Evaluation & Forecast Summary")

if eval_summary:
    clf = eval_summary.get("classification_model", {})
    reg = eval_summary.get("regression_model", {})
    leg = eval_summary.get("legacy_audit", {})
    ds_info = eval_summary.get("dataset", {})

    clf_test = clf.get("test_metrics", {})
    clf_train = clf.get("train_metrics", {})
    clf_base_maj = clf.get("baselines", {}).get("majority_class", {})
    clf_base_lr = clf.get("baselines", {}).get("logistic_regression", {})

    reg_test = reg.get("test_metrics", {})
    reg_train = reg.get("train_metrics", {})
    reg_pers = reg.get("baselines", {}).get("persistence_last_price", {})
    reg_ridge = reg.get("baselines", {}).get("ridge_regression", {})

    m_col1, m_col2 = st.columns(2, gap="large")

    with m_col1:
        st.markdown(
            '<div class="section-card">'
            '<div class="section-badge">Binary Classification · Unseen Chronological Test Set</div>'
            f"<h4 style='margin:0 0 0.25rem 0;'>{clf.get('model_name', 'Trade Profitability Classifier')}</h4>"
            f"<div style='color:#94A3B8;font-size:0.86rem;'>"
            f"Algorithm: <b>XGBClassifier</b> &nbsp;|&nbsp; "
            f"Train / Test: <b>{clf.get('training_set_size', 0):,} / {clf.get('test_set_size', 0):,}</b> trades &nbsp;|&nbsp; "
            f"Saved Model: <b>{'Loaded (No Retraining)' if 'classifier' in persisted_models else 'Missing'}</b>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test Accuracy", f"{clf_test.get('accuracy', 0):.4f}")
        c2.metric("Test Precision", f"{clf_test.get('precision', 0):.4f}")
        c3.metric("Test Recall", f"{clf_test.get('recall', 0):.4f}")
        c4.metric("Test F1", f"{clf_test.get('f1_score', 0):.4f}")
        c5.metric("Test ROC-AUC", f"{clf_test.get('roc_auc', 0):.4f}")

        clf_comp = pd.DataFrame(
            [
                {
                    "Model": "XGBClassifier (Leak-Free)",
                    "Accuracy": f"{clf_test.get('accuracy', 0):.4f}",
                    "Precision": f"{clf_test.get('precision', 0):.4f}",
                    "Recall": f"{clf_test.get('recall', 0):.4f}",
                    "F1 Score": f"{clf_test.get('f1_score', 0):.4f}",
                    "ROC-AUC": f"{clf_test.get('roc_auc', 0):.4f}",
                },
                {
                    "Model": "Logistic Regression Baseline",
                    "Accuracy": f"{clf_base_lr.get('accuracy', 0):.4f}",
                    "Precision": f"{clf_base_lr.get('precision', 0):.4f}",
                    "Recall": f"{clf_base_lr.get('recall', 0):.4f}",
                    "F1 Score": f"{clf_base_lr.get('f1_score', 0):.4f}",
                    "ROC-AUC": f"{clf_base_lr.get('roc_auc', 0):.4f}",
                },
                {
                    "Model": "Majority Class Baseline",
                    "Accuracy": f"{clf_base_maj.get('accuracy', 0):.4f}",
                    "Precision": f"{clf_base_maj.get('precision', 0):.4f}",
                    "Recall": f"{clf_base_maj.get('recall', 0):.4f}",
                    "F1 Score": f"{clf_base_maj.get('f1_score', 0):.4f}",
                    "ROC-AUC": "N/A",
                },
            ]
        )
        st.dataframe(clf_comp, **STRETCH, hide_index=True)

    with m_col2:
        st.markdown(
            '<div class="section-card">'
            '<div class="section-badge">Time-Series Regression · 1 Calendar Day Ahead</div>'
            f"<h4 style='margin:0 0 0.25rem 0;'>{reg.get('model_name', 'BTC 1-Day Price Predictor')}</h4>"
            f"<div style='color:#94A3B8;font-size:0.86rem;'>"
            f"Algorithm: <b>XGBRegressor</b> &nbsp;|&nbsp; "
            f"Train / Test: <b>{reg.get('training_set_size', 0)} / {reg.get('test_set_size', 0)}</b> consecutive days &nbsp;|&nbsp; "
            f"Saved Model: <b>{'Loaded (No Retraining)' if 'regressor' in persisted_models else 'Missing'}</b>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("Test RMSE", f"${reg_test.get('rmse', 0):,.2f}")
        r2.metric("Test MAE", f"${reg_test.get('mae', 0):,.2f}")
        r3.metric("Test R²", f"{reg_test.get('r2', 0):.4f}")

        reg_comp = pd.DataFrame(
            [
                {
                    "Model": "XGBRegressor (Return-Based)",
                    "Test RMSE": f"${reg_test.get('rmse', 0):,.2f}",
                    "Test MAE": f"${reg_test.get('mae', 0):,.2f}",
                    "Test R²": f"{reg_test.get('r2', 0):.4f}",
                },
                {
                    "Model": "Persistence Baseline (Price[t])",
                    "Test RMSE": f"${reg_pers.get('rmse', 0):,.2f}",
                    "Test MAE": f"${reg_pers.get('mae', 0):,.2f}",
                    "Test R²": f"{reg_pers.get('r2', 0):.4f}",
                },
                {
                    "Model": "Ridge Regression Baseline",
                    "Test RMSE": f"${reg_ridge.get('rmse', 0):,.2f}",
                    "Test MAE": f"${reg_ridge.get('mae', 0):,.2f}",
                    "Test R²": f"{reg_ridge.get('r2', 0):.4f}",
                },
            ]
        )
        st.dataframe(reg_comp, **STRETCH, hide_index=True)
        st.caption(
            "Note: Improvement over the persistence baseline is modest (RMSE difference "
            f"${reg_pers.get('rmse', 0) - reg_test.get('rmse', 0):,.2f}; MAE slightly higher than persistence), "
            "reflecting near-random-walk short-horizon BTC price dynamics."
        )

    if btc_forecast_df is not None and not btc_forecast_df.empty:
        st.markdown("#### BTC 1-Day-Ahead Forecast vs Actual (Unseen Chronological Test Set)")
        st.plotly_chart(plot_btc_price_forecast(btc_forecast_df), **STRETCH)

        rmse_diff = reg_pers.get("rmse", 0) - reg_test.get("rmse", 0)
        mae_diff = reg_pers.get("mae", 0) - reg_test.get("mae", 0)
        err_summary = pd.DataFrame(
            [
                {
                    "Evaluated Series (n=49 days)": "XGBoost Regressor (1-Day Ahead)",
                    "RMSE (USD)": f"${reg_test.get('rmse', 0):,.2f}",
                    "MAE (USD)": f"${reg_test.get('mae', 0):,.2f}",
                    "R²": f"{reg_test.get('r2', 0):.4f}",
                    "vs Persistence": f"RMSE {'-' if rmse_diff >= 0 else '+'}${abs(rmse_diff):,.2f} | MAE {'-' if mae_diff >= 0 else '+'}${abs(mae_diff):,.2f}",
                },
                {
                    "Evaluated Series (n=49 days)": "Persistence Baseline (Price[t])",
                    "RMSE (USD)": f"${reg_pers.get('rmse', 0):,.2f}",
                    "MAE (USD)": f"${reg_pers.get('mae', 0):,.2f}",
                    "R²": f"{reg_pers.get('r2', 0):.4f}",
                    "vs Persistence": "Reference Baseline",
                },
            ]
        )
        st.dataframe(err_summary, **STRETCH, hide_index=True)

    st.markdown("---")
    st.subheader("Verified Model Details")

    clf_features = clf.get("feature_list", [])
    reg_features = reg.get("feature_list", [])

    def _present(cols, source):
        return [c for c in cols if c in source]

    with st.expander("1. Dataset Information", expanded=False):
        st.markdown(
            f"- **Source:** Hyperliquid DEX historical trade fills (`processed_data.csv`)\n"
            f"- **Total Records:** `{ds_info.get('source_records', len(data)):,}` rows (`{ds_info.get('unique_accounts', 0)}` accounts, `{ds_info.get('unique_coins', 0)}` unique assets)\n"
            f"- **BTC Subset:** `{ds_info.get('btc_records', 0):,}` BTC trade fills\n"
            f"- **Observed Coverage (IST):** `{date_range_str}`\n"
            f"- **Fear & Greed Index:** `{'Available' if ds_info.get('fear_greed_available') else 'Not available in dataset'}`"
        )

    with st.expander("2. Classification Model", expanded=False):
        st.markdown(
            f"- **Model:** `{clf.get('model_name', 'N/A')}` (`{clf.get('model_type', 'N/A')}`)\n"
            f"- **Target:** `{clf.get('prediction_target', 'N/A')}`\n"
            f"- **Split:** `{clf.get('training_set_size', 0):,}` train (`{clf.get('train_date_range', 'N/A')}`) / `{clf.get('test_set_size', 0):,}` test (`{clf.get('test_date_range', 'N/A')}`)\n"
            f"- **Hyperparameters:** `{clf.get('best_params', {})}`\n"
            f"- **Train Metrics (Overfitting Check):** Accuracy `{clf_train.get('accuracy', 0):.4f}`, Precision `{clf_train.get('precision', 0):.4f}`, Recall `{clf_train.get('recall', 0):.4f}`, F1 `{clf_train.get('f1_score', 0):.4f}`"
        )

    with st.expander(f"3. Classification Features ({len(clf_features)} input features → {clf.get('encoded_feature_count', len(clf_features))} encoded)", expanded=False):
        clf_groups = {
            "Price and moving averages": _present(
                ["Execution Price", "MA_7", "MA_14", "MA_30", "price_return_1", "rolling_vol_7", "ma_diff_7_14", "ma_diff_7_30", "price_to_ma7"],
                clf_features,
            ),
            "Trade volume and size": _present(
                ["Size Tokens", "Size USD", "vol_usd_ma7", "vol_ratio_7", "log_size_usd", "log_size_tokens"],
                clf_features,
            ),
            "Position and fees": _present(
                ["Start Position", "abs_start_pos", "pos_to_size_ratio", "Fee", "fee_ratio"],
                clf_features,
            ),
            "Trading activity and time": _present(
                ["Crossed_int", "dt_diff_sec", "coin_dt_diff_sec", "hour", "dayofweek", "is_weekend"],
                clf_features,
            ),
            "Categorical features": _present(
                ["Coin_grouped", "Side", "Direction"],
                clf_features,
            ),
        }
        for group_name, cols in clf_groups.items():
            st.markdown(f"- **{group_name} ({len(cols)}):** `{', '.join(cols)}`")

    with st.expander("4. Regression Model", expanded=False):
        st.markdown(
            f"- **Model:** `{reg.get('model_name', 'N/A')}` (`{reg.get('model_type', 'N/A')}`)\n"
            f"- **Target:** `{reg.get('prediction_target', 'N/A')}`\n"
            f"- **Prediction Horizon:** `{reg.get('prediction_horizon', 'N/A')}`\n"
            f"- **Split:** `{reg.get('training_set_size', 0)}` train (`{reg.get('train_date_range', 'N/A')}`) / `{reg.get('test_set_size', 0)}` test (`{reg.get('test_date_range', 'N/A')}`)\n"
            f"- **Hyperparameters:** `{reg.get('best_params', {})}`\n"
            f"- **Train Metrics (Overfitting Check):** RMSE `${reg_train.get('rmse', 0):,.2f}`, MAE `${reg_train.get('mae', 0):,.2f}`, R² `{reg_train.get('r2', 0):.4f}`"
        )

    with st.expander(f"5. Regression Features ({len(reg_features)} features)", expanded=False):
        reg_groups = {
            "Historical returns": _present(["ret_1d", "ret_3d", "ret_7d"], reg_features),
            "Moving averages": _present(["ma7_diff", "ma14_diff", "ma30_diff"], reg_features),
            "Volatility": _present(["vol_7d", "hl_spread"], reg_features),
            "Volume": _present(["vol_ratio_7d", "log_volume_usd"], reg_features),
            "Trading activity": _present(["trade_count"], reg_features),
        }
        for group_name, cols in reg_groups.items():
            st.markdown(f"- **{group_name} ({len(cols)}):** `{', '.join(cols)}`")

    with st.expander("6. Evaluation Methodology", expanded=False):
        st.markdown(
            f"- **Classification:** {clf.get('methodology', 'N/A')}\n"
            f"- **BTC Price Regression:** {reg.get('methodology', 'N/A')}\n"
            f"- **Legacy Leakage Audit:** Reproducing the original notebook (with `Close` PnL, identifiers, and random 80/20 split) yields Accuracy `{leg.get('accuracy', 'N/A')}`, Precision `{leg.get('precision', 'N/A')}`, Recall `{leg.get('recall', 'N/A')}`, F1 `{leg.get('f1_score', 'N/A')}` — confirming the prior `0.848 / 0.680` numbers were inflated by target leakage."
        )

    with st.expander("7. Known Limitations", expanded=False):
        for item in clf.get("limitations", []) + reg.get("limitations", []):
            st.markdown(f"- {item}")

st.markdown("---")
st.subheader("Data and Methodology Limitations")
if eval_summary:
    _reg_t = eval_summary.get("regression_model", {}).get("test_metrics", {})
    _reg_p = eval_summary.get("regression_model", {}).get("baselines", {}).get("persistence_last_price", {})
    _reg_tr = eval_summary.get("regression_model", {}).get("training_set_size", 0)
    _reg_te = eval_summary.get("regression_model", {}).get("test_set_size", 0)
    _ds_acc = eval_summary.get("dataset", {}).get("unique_accounts", 0)
    _persistence_line = (
        f"Short-horizon BTC prices closely approximate a random walk; the persistence baseline "
        f"(RMSE `${_reg_p.get('rmse', 0):,.2f}`, MAE `${_reg_p.get('mae', 0):,.2f}`, R² `{_reg_p.get('r2', 0):.4f}`) "
        f"performs similarly to the `XGBRegressor` "
        f"(RMSE `${_reg_t.get('rmse', 0):,.2f}`, MAE `${_reg_t.get('mae', 0):,.2f}`, R² `{_reg_t.get('r2', 0):.4f}`)."
    )
    _sample_line = f"Resampling sparse BTC fills into strictly consecutive 1-day pairs yields `{_reg_tr + _reg_te}` observations (`{_reg_tr}` train / `{_reg_te}` unseen test days)."
else:
    _ds_acc = 32
    _persistence_line = "Short-horizon BTC prices closely approximate a random walk; the persistence baseline performs similarly to `XGBRegressor`."
    _sample_line = "Resampling sparse BTC fills into strictly consecutive 1-day pairs yields a small daily sample."

st.markdown(
    f"""
    - **Trade Log vs Market OHLCV:** The dataset consists of Hyperliquid DEX trade fills across {_ds_acc} tracked accounts rather than a continuous exchange-wide OHLCV candlestick feed.
    - **No Verified Sentiment Data:** No Fear & Greed Index dataset or sentiment column is present in `processed_data.csv`, so sentiment analysis cannot be performed.
    - **Profitability Target Definition:** The existing `Profitability` label is derived from row-wise Closed PnL comparison (`Close > Close.shift(1)`), where opening trades always have `Close = 0.0`, and does not necessarily reflect true net trade profitability.
    - **Small BTC Regression Sample:** {_sample_line}
    - **Persistence Parity:** {_persistence_line}
    - **Experimental Scope:** All models and metrics are for historical analytical evaluation only and should not be treated as production-grade financial forecasting.
    """
)

if report_text:
    with st.expander("Full Evaluation Report (`outputs/model_report.txt`)", expanded=False):
        st.text(report_text)
else:
    st.warning("Evaluation report (`outputs/model_report.txt`) not found.")

if val_eval_summary:
    st.markdown("---")
    st.subheader("Validated Methodological Extensions (Separate Pipelines)")
    st.caption(
        "These separate validation pipelines preserve the legacy/reference models above for comparison while "
        "addressing trade-level net PnL reconstruction, entry-time prediction timing, and walk-forward regression testing."
    )

    vc = val_eval_summary.get("validated_classification", {})
    vr = val_eval_summary.get("regression_walk_forward", {})
    vc_def = vc.get("test_metrics_default_threshold", {})
    vc_tun = vc.get("test_metrics_cv_tuned_threshold", {})
    vc_audit = vc.get("cycle_reconstruction_audit", {})
    vc_maj = vc.get("baselines", {}).get("majority_class", {})
    vc_lr = vc.get("baselines", {}).get("logistic_regression", {})

    v_col1, v_col2 = st.columns(2, gap="large")
    with v_col1:
        st.markdown(
            '<div class="section-card">'
            '<div class="section-badge">Validated Completed-Trade Net PnL · At Entry (t_entry)</div>'
            f"<h4 style='margin:0 0 0.25rem 0;'>{vc.get('model_name', 'Validated Trade Classifier')}</h4>"
            f"<div style='color:#94A3B8;font-size:0.86rem;'>"
            f"Target: <b>sum(Close) - sum(Fee_USD) &gt; 0</b> &nbsp;|&nbsp; "
            f"Cycles: <b>{vc_audit.get('reconstructed_cycles', 0):,}</b> ({vc_audit.get('clean_cycle_fills', 0):,} fills) &nbsp;|&nbsp; "
            f"Train/Test: <b>{vc.get('training_set_size', 0):,} / {vc.get('test_set_size', 0):,}</b> &nbsp;|&nbsp; "
            f"Saved: <b>{'Loaded' if 'validated_classifier' in persisted_models else 'Missing'}</b>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        vm1, vm2, vm3, vm4, vm5 = st.columns(5)
        vm1.metric("Accuracy (0.50)", f"{vc_def.get('accuracy', 0):.4f}")
        vm2.metric("F1 Score", f"{vc_def.get('f1_score', 0):.4f}")
        vm3.metric("ROC-AUC", f"{vc_def.get('roc_auc', 0):.4f}")
        vm4.metric("PR-AUC", f"{vc_def.get('pr_auc', 0):.4f}")
        vm5.metric("Brier Score", f"{vc_def.get('brier_score', 0):.4f}")

        val_comp = pd.DataFrame(
            [
                {
                    "Pipeline (Unseen n=756)": "XGBClassifier (th=0.50)",
                    "Accuracy": f"{vc_def.get('accuracy', 0):.4f}",
                    "Precision": f"{vc_def.get('precision', 0):.4f}",
                    "Recall": f"{vc_def.get('recall', 0):.4f}",
                    "F1": f"{vc_def.get('f1_score', 0):.4f}",
                    "ROC-AUC": f"{vc_def.get('roc_auc', 0):.4f}",
                    "PR-AUC": f"{vc_def.get('pr_auc', 0):.4f}",
                },
                {
                    "Pipeline (Unseen n=756)": f"XGBClassifier (CV th={vc_tun.get('threshold', 0.7):.2f})",
                    "Accuracy": f"{vc_tun.get('accuracy', 0):.4f}",
                    "Precision": f"{vc_tun.get('precision', 0):.4f}",
                    "Recall": f"{vc_tun.get('recall', 0):.4f}",
                    "F1": f"{vc_tun.get('f1_score', 0):.4f}",
                    "ROC-AUC": f"{vc_def.get('roc_auc', 0):.4f}",
                    "PR-AUC": f"{vc_def.get('pr_auc', 0):.4f}",
                },
                {
                    "Pipeline (Unseen n=756)": "Logistic Regression",
                    "Accuracy": f"{vc_lr.get('accuracy', 0):.4f}",
                    "Precision": f"{vc_lr.get('precision', 0):.4f}",
                    "Recall": f"{vc_lr.get('recall', 0):.4f}",
                    "F1": f"{vc_lr.get('f1_score', 0):.4f}",
                    "ROC-AUC": f"{vc_lr.get('roc_auc', 0):.4f}",
                    "PR-AUC": f"{vc_lr.get('pr_auc', 0):.4f}",
                },
                {
                    "Pipeline (Unseen n=756)": "Majority Baseline",
                    "Accuracy": f"{vc_maj.get('accuracy', 0):.4f}",
                    "Precision": f"{vc_maj.get('precision', 0):.4f}",
                    "Recall": f"{vc_maj.get('recall', 0):.4f}",
                    "F1": f"{vc_maj.get('f1_score', 0):.4f}",
                    "ROC-AUC": "0.5000",
                    "PR-AUC": f"{vc.get('test_positive_rate', 0):.4f}",
                },
            ]
        )
        st.dataframe(val_comp, **STRETCH, hide_index=True)
        cm_def = vc_def.get("confusion_matrix", [[0, 0], [0, 0]])
        cm_tun = vc_tun.get("confusion_matrix", [[0, 0], [0, 0]])
        st.caption(
            f"Prediction Point: {vc.get('prediction_point', 'N/A')} | "
            f"Confusion Matrix (th=0.50): TN={cm_def[0][0]}, FP={cm_def[0][1]}, FN={cm_def[1][0]}, TP={cm_def[1][1]} | "
            f"(th={vc_tun.get('threshold', 0.7):.2f}): TN={cm_tun[0][0]}, FP={cm_tun[0][1]}, FN={cm_tun[1][0]}, TP={cm_tun[1][1]}."
        )

    with v_col2:
        vr_ds = vr.get("dataset_audit", {})
        vr_h = vr.get("holdout_49d_audit", {})
        vr_sum = vr.get("walk_forward_summary", {})
        st.markdown(
            '<div class="section-card">'
            '<div class="section-badge">Trade-Derived Execution Prices · Walk-Forward Validation</div>'
            "<h4 style='margin:0 0 0.25rem 0;'>BTC Walk-Forward & Directional Audit</h4>"
            "<div style='color:#94A3B8;font-size:0.86rem;'>"
            f"Active BTC Days: <b>{vr_ds.get('active_btc_trading_days', 0)} / {vr_ds.get('calendar_span_days', 0)}</b> "
            f"({vr_ds.get('missing_calendar_days', 0)} missing) &nbsp;|&nbsp; "
            f"External OHLCV: <b>{'Yes' if vr_ds.get('external_ohlcv_available') else 'No (32-account trade fills only)'}</b>"
            "</div></div>",
            unsafe_allow_html=True,
        )
        wm1, wm2, wm3 = st.columns(3)
        wm1.metric("49d Directional Acc (XGB)", f"{vr_h.get('xgb_directional_accuracy', 0):.2%}")
        wm2.metric("WF Mean XGB RMSE", f"${vr_sum.get('mean_xgb_rmse', 0):,.2f}")
        wm3.metric("WF Mean Pers. RMSE", f"${vr_sum.get('mean_persistence_rmse', 0):,.2f}")

        wf_rows = pd.DataFrame(vr.get("walk_forward_folds", []))
        if not wf_rows.empty:
            wf_display = wf_rows[
                ["fold", "train_size", "test_range", "xgb_rmse", "persistence_rmse", "xgb_r2", "xgb_directional_accuracy"]
            ].rename(
                columns={
                    "fold": "Fold",
                    "train_size": "Train Days",
                    "test_range": "Test Window",
                    "xgb_rmse": "XGB RMSE ($)",
                    "persistence_rmse": "Pers. RMSE ($)",
                    "xgb_r2": "XGB R²",
                    "xgb_directional_accuracy": "Dir Acc",
                }
            )
            st.dataframe(wf_display, **STRETCH, hide_index=True)
        st.caption(
            f"XGB beat persistence RMSE in {vr_sum.get('folds_xgb_beats_persistence_rmse', 0)}/{vr_sum.get('total_folds', 4)} walk-forward folds; "
            f"49-day holdout residual mean=${vr_h.get('xgb_residual_mean_usd', 0):,.2f}, std=${vr_h.get('xgb_residual_std_usd', 0):,.2f}. "
            "Experimental trade-derived price estimates only—not exchange-wide market forecasts."
        )

    cal_df = pd.DataFrame(vc.get("calibration_bins_quantile", []))
    with st.expander("Validated Classifier Probability Calibration & SHAP Explainability", expanded=False):
        if not cal_df.empty:
            st.markdown("**Quantile Calibration Curve (Unseen Test Set, n=756)**")
            st.dataframe(cal_df, **STRETCH, hide_index=True)
        val_shap_sum = os.path.join(BASE_DIR, "outputs", "validated_shap_summary.png")
        val_shap_dep = os.path.join(BASE_DIR, "outputs", "validated_shap_dependence.png")
        if os.path.exists(val_shap_sum):
            s_c1, s_c2 = st.columns(2)
            with s_c1:
                st.image(val_shap_sum, caption="Validated Entry-Time SHAP Summary (Unseen Test Split)")
            with s_c2:
                if os.path.exists(val_shap_dep):
                    st.image(val_shap_dep, caption="Validated Entry-Time SHAP Dependence (Unseen Test Split)")
            st.caption(
                "SHAP values explain model feature attributions on unseen test trades; they do not imply causal market effects."
            )

    if val_report_text:
        with st.expander("Validated Methodology Report (`outputs/validated_model_report.txt`)", expanded=False):
            st.text(val_report_text)
