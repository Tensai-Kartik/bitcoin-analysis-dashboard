import pandas as pd
import plotly.graph_objects as go

from utils.feature_engineering import parse_timestamps
from utils.visualization import _apply_dark_style


def _detect_date_column(df):
    for candidate in ("Timestamp IST", "Date", "Datetime", "Timestamp"):
        if candidate in df.columns:
            return candidate
    return None


def _detect_price_column(df):
    for col in ("Execution Price", "ExecutionPrice", "Price", "Close"):
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return col
    numeric = df.select_dtypes(include="number").columns
    return numeric[0] if len(numeric) > 0 else None


def interactive_price_chart(df, coin="BTC"):
    """Build an interactive Execution Price + causal Moving Averages chart for a single asset."""
    dff = df.copy()
    if "Coin" in dff.columns and coin and coin != "All":
        dff = dff[dff["Coin"] == coin].copy()
        if dff.empty:
            raise ValueError(f"No data available for selected asset '{coin}'.")

    price_col = _detect_price_column(dff)
    if price_col is None:
        raise ValueError("No suitable numeric price column found for interactive chart.")

    dff["_parsed_dt"] = parse_timestamps(dff)
    dff = dff.dropna(subset=["_parsed_dt", price_col]).sort_values("_parsed_dt")
    if dff.empty:
        raise ValueError("No valid timestamped price rows available to plot.")

    series_styles = {
        price_col: dict(color="#38BDF8", width=2.0, dash="solid"),
        "MA_7": dict(color="#F59E0B", width=1.6, dash="solid"),
        "MA_14": dict(color="#10B981", width=1.6, dash="dash"),
        "MA_30": dict(color="#A855F7", width=1.8, dash="dot"),
    }

    ma_cols = [
        c
        for c in ("MA_7", "MA_14", "MA_30")
        if c in dff.columns and pd.api.types.is_numeric_dtype(dff[c]) and dff[c].notna().any()
    ]

    fig = go.Figure()
    for col in [price_col] + ma_cols:
        style = series_styles.get(col, dict(width=1.5))
        fig.add_trace(
            go.Scatter(
                x=dff["_parsed_dt"],
                y=dff[col],
                mode="lines",
                name=col,
                line=style,
                hovertemplate=f"{col}: $%{{y:,.4f}}<extra></extra>",
            )
        )

    title_coin = coin if coin else "All Assets"
    _apply_dark_style(
        fig,
        height=560,
        title=f"{title_coin} — {price_col} & Causal Moving Averages ({len(dff):,} fills)",
        xaxis_title="Date (IST)",
        yaxis_title=f"{price_col} (USD)",
        yaxis_tickprefix="$",
        xaxis_tickformat="%b %Y",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        xaxis_rangeslider_visible=True,
        margin=dict(l=70, r=30, t=90, b=55),
    )
    return fig
