import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.feature_engineering import parse_timestamps


EXCLUDED_CORR_COLS = {"Order ID", "Trade ID", "Timestamp"}

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(19, 26, 42, 0.72)",
    plot_bgcolor="rgba(11, 15, 25, 0.65)",
    font=dict(color="#E6EDF3", size=12),
    title_font=dict(size=16, color="#F8FAFC"),
    margin=dict(l=55, r=30, t=75, b=55),
)


def _apply_dark_style(fig, **overrides):
    layout = {**DARK_LAYOUT, **overrides}
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    return fig


def _detect_date_column(df):
    for candidate in ("Timestamp IST", "Date", "Datetime", "Timestamp"):
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        name = col.lower()
        if "timestamp" in name or "date" in name or "time" in name:
            return col
    return None


def _detect_fg_column(df):
    """Detect an actual Fear & Greed / sentiment column without mislabeling price or size."""
    for col in df.columns:
        name = col.lower()
        if any(k in name for k in ("fear", "greed", "fgi", "sentiment")):
            if pd.api.types.is_numeric_dtype(df[col]):
                return col
    return None


def has_fear_greed_data(df):
    return _detect_fg_column(df) is not None


def plot_profitability_counts(df):
    if "Profitability" not in df.columns:
        raise ValueError("Required column 'Profitability' not found in dataset.")
    series = df["Profitability"].dropna()
    if series.empty:
        raise ValueError("No non-null values found in 'Profitability'.")

    total = len(series)
    counts = series.value_counts().sort_index().reset_index()
    counts.columns = ["Profitability", "Count"]
    label_map = {0: "Class 0 — Non-Higher PnL", 1: "Class 1 — Higher PnL"}
    counts["Label"] = counts["Profitability"].map(lambda v: label_map.get(v, f"Class {v}"))
    counts["Percentage"] = counts["Count"] / total * 100.0
    counts["TextLabel"] = counts.apply(
        lambda r: f"{int(r['Count']):,} ({r['Percentage']:.2f}%)", axis=1
    )

    fig = px.bar(
        counts,
        x="Label",
        y="Count",
        text="TextLabel",
        color="Label",
        title=f"Trade Profitability Class Distribution (Total Observations: {total:,})",
        color_discrete_sequence=["#6366F1", "#10B981"],
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(size=13, color="#F8FAFC"),
        hovertemplate="<b>%{x}</b><br>Trades: %{y:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>",
        customdata=counts[["Percentage"]].values,
    )
    _apply_dark_style(
        fig,
        height=440,
        xaxis_title="Profitability Class",
        yaxis_title="Number of Trades",
        showlegend=False,
        yaxis_range=[0, counts["Count"].max() * 1.18],
        yaxis_tickformat=",",
    )
    return fig


def plot_fear_greed_timeseries(df):
    """Plot genuine Fear & Greed Index time series if present; otherwise raise an informative error."""
    fg_col = _detect_fg_column(df)
    if fg_col is None:
        raise ValueError(
            "Fear & Greed Index data is not present in the current dataset "
            "(no FearGreedIndex or sentiment column found)."
        )
    dfc = df.copy()
    dfc["_parsed_dt"] = parse_timestamps(dfc)
    dfc = dfc.dropna(subset=["_parsed_dt", fg_col]).sort_values("_parsed_dt")
    if dfc.empty:
        raise ValueError("No valid timestamped Fear & Greed records available to plot.")

    fig = px.line(dfc, x="_parsed_dt", y=fg_col, title=f"{fg_col} Over Time")
    _apply_dark_style(fig, height=460, xaxis_title="Date (IST)", yaxis_title=fg_col)
    return fig


def plot_execution_price_and_size(df, coin="BTC"):
    """Plot Execution Price and Size Tokens over properly parsed timestamps."""
    dfc = df.copy()
    if "Coin" in dfc.columns and coin and coin != "All":
        dfc = dfc[dfc["Coin"] == coin].copy()
    if dfc.empty:
        raise ValueError(f"No trade records found for Asset='{coin}'.")
    if "Execution Price" not in dfc.columns or "Size Tokens" not in dfc.columns:
        raise ValueError("Required columns 'Execution Price' and 'Size Tokens' not found.")

    dfc["_parsed_dt"] = parse_timestamps(dfc)
    dfc = dfc.dropna(subset=["_parsed_dt", "Execution Price", "Size Tokens"]).sort_values("_parsed_dt")
    if dfc.empty:
        raise ValueError("No valid timestamped records available for Execution Price and Size Tokens.")

    if len(dfc) > 500:
        size_series = dfc.set_index("_parsed_dt")["Size Tokens"].resample("1D").sum()
        size_series = size_series[size_series > 0]
        size_x, size_y = size_series.index, size_series.values
        size_label = "Daily Size (Tokens)"
    else:
        size_x, size_y = dfc["_parsed_dt"], dfc["Size Tokens"]
        size_label = "Trade Size (Tokens)"

    title_coin = coin if coin else "All Assets"
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            f"{title_coin} Execution Price (USD)",
            f"{title_coin} Volume ({size_label})",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=dfc["_parsed_dt"],
            y=dfc["Execution Price"],
            mode="lines",
            name="Execution Price (USD)",
            line=dict(color="#38BDF8", width=1.8),
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Execution Price: $%{y:,.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=size_x,
            y=size_y,
            name=size_label,
            marker_color="#F59E0B",
            opacity=0.85,
            hovertemplate="%{x|%Y-%m-%d}<br>Volume: %{y:,.2f} tokens<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Execution Price (USD)", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Tokens", tickformat=",", row=2, col=1)
    fig.update_xaxes(title_text="Date (IST)", tickformat="%b %Y", row=2, col=1)
    _apply_dark_style(
        fig,
        height=600,
        title_text=f"{title_coin} Market Activity: Execution Price & Token Volume ({len(dfc):,} fills)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(l=65, r=30, t=95, b=55),
    )
    return fig


def plot_correlation_matrix(df):
    numeric_df = df.select_dtypes(include="number").copy()
    drop_cols = [c for c in EXCLUDED_CORR_COLS if c in numeric_df.columns]
    if drop_cols:
        numeric_df = numeric_df.drop(columns=drop_cols)

    # Drop columns with >50% missing values or zero variance
    valid_cols = [
        c
        for c in numeric_df.columns
        if numeric_df[c].isna().mean() <= 0.5 and numeric_df[c].nunique(dropna=True) > 1
    ]
    numeric_df = numeric_df[valid_cols]

    if numeric_df.shape[1] < 2:
        raise ValueError("Not enough valid numeric feature columns available for correlation matrix.")

    corr = numeric_df.corr()
    corr = corr.dropna(how="all", axis=0).dropna(how="all", axis=1).round(2)
    if corr.shape[0] < 2:
        raise ValueError("Correlation matrix produced insufficient non-NaN columns.")

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        aspect="auto",
        title="Numeric Feature Correlation Matrix (Excluding Identifier Columns)",
    )
    fig.update_traces(
        hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Pearson r: %{z:.2f}<extra></extra>"
    )
    fig.update_xaxes(tickangle=-35, side="bottom")
    _apply_dark_style(
        fig,
        height=640,
        coloraxis_colorbar=dict(title="Pearson r"),
        margin=dict(l=110, r=40, t=75, b=110),
    )
    return fig


def plot_btc_price_forecast(forecast_df):
    """Plot unseen test-set BTC 1-day-ahead predictions vs actual and persistence baseline."""
    if forecast_df is None or forecast_df.empty:
        raise ValueError("No BTC price forecast data available.")

    dfc = forecast_df.copy()
    if "Date" in dfc.columns:
        dfc["Date"] = pd.to_datetime(dfc["Date"], errors="coerce")
        dfc = dfc.dropna(subset=["Date"]).sort_values("Date")
    if dfc.empty:
        raise ValueError("No valid dated rows in BTC price forecast data.")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dfc["Date"],
            y=dfc["Actual_Next_Day_Price_USD"],
            mode="lines+markers",
            name="Actual Next-Day BTC Price",
            line=dict(color="#38BDF8", width=2.4),
            marker=dict(size=6),
            hovertemplate="Actual: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dfc["Date"],
            y=dfc["XGB_Predicted_Next_Day_USD"],
            mode="lines+markers",
            name="XGBoost Regressor (1-Day Ahead)",
            line=dict(color="#10B981", width=2.1, dash="dot"),
            marker=dict(size=5, symbol="diamond"),
            hovertemplate="XGBoost: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dfc["Date"],
            y=dfc["Persistence_Baseline_USD"],
            mode="lines",
            name="Persistence Baseline (Price[t])",
            line=dict(color="#94A3B8", width=1.8, dash="dash"),
            hovertemplate="Persistence: $%{y:,.2f}<extra></extra>",
        )
    )
    _apply_dark_style(
        fig,
        height=500,
        title=f"BTC 1-Day-Ahead Forecast vs Actual (Unseen Test Split, n={len(dfc)} days)",
        xaxis_title="Reference Date (t)",
        yaxis_title="Next-Day BTC Execution Price (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",",
        xaxis_tickformat="%b %d, %Y",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=70, r=30, t=90, b=55),
    )
    return fig
