import plotly.express as px
import pandas as pd

def _detect_date_column(df):
    for col in df.columns:
        name = col.lower()
        if "timestamp" in name or "date" in name or "time" in name:
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() > 0:
                    return col
            except:
                continue
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None

def _detect_price_column(df):
    candidates = ["Close", "Execution Price", "ExecutionPrice", "Price"]
    for c in candidates:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            return c
    numeric = df.select_dtypes(include="number").columns
    return numeric[0] if len(numeric) > 0 else None

def interactive_price_chart(df):
    dff = df.copy()
    date_col = _detect_date_column(dff)
    price_col = _detect_price_column(dff)
    if date_col is None or price_col is None:
        raise ValueError("No suitable date or price column found for interactive chart")
    dff[date_col] = pd.to_datetime(dff[date_col], errors="coerce")
    ma_cols = [c for c in ("MA_7", "MA_14", "MA_30") if c in dff.columns and pd.api.types.is_numeric_dtype(dff[c])]
    y_cols = [price_col] + ma_cols
    fig = px.line(dff.sort_values(date_col), x=date_col, y=y_cols, title="Price and Moving Averages")
    fig.update_layout(xaxis_title="Date", yaxis_title=price_col)
    return fig
