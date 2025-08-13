import pandas as pd
import plotly.express as px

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

def _detect_fg_column(df):
    for col in df.columns:
        if any(k in col.lower() for k in ("fear", "greed", "index")):
            if pd.api.types.is_numeric_dtype(df[col]):
                return col
    if "Profitability" in df.columns and pd.api.types.is_numeric_dtype(df["Profitability"]):
        return "Profitability"
    if "Execution Price" in df.columns and pd.api.types.is_numeric_dtype(df["Execution Price"]):
        return "Execution Price"
    if "Size Tokens" in df.columns and pd.api.types.is_numeric_dtype(df["Size Tokens"]):
        return "Size Tokens"
    numeric = df.select_dtypes(include="number").columns
    return numeric[0] if len(numeric) > 0 else None

def plot_profitability_counts(df):
    target_col = None
    if "Profitability" in df.columns:
        target_col = "Profitability"
    elif "Execution Price" in df.columns:
        target_col = "Execution Price"
    elif "Size Tokens" in df.columns:
        target_col = "Size Tokens"
    if target_col is None:
        raise ValueError("No valid column found for profitability counts")
    counts = df[target_col].value_counts().reset_index()
    counts.columns = [target_col, "Count"]
    fig = px.bar(counts, x=target_col, y="Count", title=f"{target_col} Counts")
    return fig

def plot_fear_greed_timeseries(df):
    dfc = df.copy()
    date_col = _detect_date_column(dfc)
    y_col = _detect_fg_column(dfc)
    if date_col is None or y_col is None:
        raise ValueError("Suitable date or numeric column for timeseries not found")
    dfc[date_col] = pd.to_datetime(dfc[date_col], errors="coerce")
    dfc = dfc.sort_values(date_col)
    fig = px.line(dfc, x=date_col, y=y_col, title=f"{y_col} Over Time")
    fig.update_layout(xaxis_title="Date", yaxis_title=y_col)
    return fig

def plot_correlation_matrix(df):
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] == 0:
        raise ValueError("No numeric columns available for correlation matrix")
    corr = numeric_df.corr()
    fig = px.imshow(corr, text_auto=True, title="Correlation Matrix")
    return fig
