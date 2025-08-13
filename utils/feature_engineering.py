import pandas as pd

def add_profitability_column(df):
    df["Profitability"] = (df["Close"] > df["Close"].shift(1)).astype(int)
    return df

def add_moving_averages(df, windows=[7, 14, 30]):
    for w in windows:
        df[f"MA_{w}"] = df["Close"].rolling(window=w).mean()
    return df
