import numpy as np
import pandas as pd


LEAKAGE_AND_ID_COLS = [
    "Close",
    "Profitability",
    "Account",
    "Transaction Hash",
    "Order ID",
    "Trade ID",
    "Timestamp IST",
    "Timestamp",
]

CLASSIFICATION_NUMERIC_FEATURES = [
    "Execution Price",
    "Size Tokens",
    "Size USD",
    "Start Position",
    "Crossed_int",
    "Fee",
    "MA_7",
    "MA_14",
    "MA_30",
    "price_return_1",
    "rolling_vol_7",
    "ma_diff_7_14",
    "ma_diff_7_30",
    "price_to_ma7",
    "vol_usd_ma7",
    "vol_ratio_7",
    "log_size_usd",
    "log_size_tokens",
    "fee_ratio",
    "abs_start_pos",
    "pos_to_size_ratio",
    "dt_diff_sec",
    "coin_dt_diff_sec",
    "hour",
    "dayofweek",
    "is_weekend",
]

CLASSIFICATION_CATEGORICAL_FEATURES = [
    "Coin_grouped",
    "Side",
    "Direction",
]

BTC_REGRESSION_FEATURES = [
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "vol_7d",
    "ma7_diff",
    "ma14_diff",
    "ma30_diff",
    "hl_spread",
    "vol_ratio_7d",
    "log_volume_usd",
    "trade_count",
]

PERP_DIRECTIONS = {
    "Open Long",
    "Close Long",
    "Open Short",
    "Close Short",
    "Long > Short",
    "Short > Long",
    "Auto-Deleveraging",
    "Liquidated Isolated Short",
    "Settlement",
}

VALIDATED_ENTRY_NUMERIC_FEATURES = [
    "is_perp",
    "Crossed",
    "entry_price",
    "log_init_order_usd",
    "init_order_fills",
    "entry_fee_bps",
    "ma_diff_7_14",
    "ma_diff_7_30",
    "price_to_ma7",
    "ret_1",
    "ret_5",
    "vol_7",
    "vol_ratio_7",
    "coin_dt_diff_sec",
    "hour",
    "dayofweek",
    "is_weekend",
]

VALIDATED_ENTRY_CATEGORICAL_FEATURES = [
    "Coin_grouped",
    "Side",
    "Direction",
]


def parse_timestamps(df):
    """Parse Timestamp IST (DD-MM-YYYY HH:MM) cleanly without day/month swapping."""
    if "Timestamp IST" in df.columns:
        parsed = pd.to_datetime(df["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce")
        if parsed.isna().any():
            fallback = pd.to_datetime(df.loc[parsed.isna(), "Timestamp IST"], dayfirst=True, errors="coerce")
            parsed.loc[parsed.isna()] = fallback
        return parsed
    if "Date" in df.columns:
        return pd.to_datetime(df["Date"], errors="coerce")
    if "Timestamp" in df.columns and pd.api.types.is_numeric_dtype(df["Timestamp"]):
        return pd.to_datetime(df["Timestamp"], unit="ms", errors="coerce")
    raise ValueError("No supported timestamp column found.")


def sort_chronologically(df):
    """Sort trade records chronologically by parsed Timestamp IST with deterministic tie-breaking."""
    out = df.copy()
    out["_parsed_dt"] = parse_timestamps(out)
    out["_orig_order"] = np.arange(len(out))
    out = out.sort_values(["_parsed_dt", "_orig_order"], kind="mergesort").reset_index(drop=True)
    return out


def add_profitability_column(df, overwrite=False):
    """Preserve existing Profitability target or compute it on raw data if missing."""
    out = df.copy()
    if "Profitability" in out.columns and not overwrite:
        return out
    if "Close" not in out.columns:
        raise ValueError("Cannot derive Profitability: 'Close' column is missing.")
    out["Profitability"] = (out["Close"] > out["Close"].shift(1)).astype(int)
    return out


def add_moving_averages(df, windows=(7, 14, 30), price_col="Execution Price", group_col="Coin"):
    """Compute causal per-coin rolling moving averages on Execution Price in chronological order."""
    if price_col not in df.columns:
        raise ValueError(f"Expected price column '{price_col}' not found.")
    out = sort_chronologically(df)
    if group_col in out.columns:
        grouped = out.groupby(group_col, sort=False)[price_col]
        for w in windows:
            out[f"MA_{w}"] = grouped.transform(lambda s: s.rolling(window=w, min_periods=1).mean())
    else:
        for w in windows:
            out[f"MA_{w}"] = out[price_col].rolling(window=w, min_periods=1).mean()
    out = out.drop(columns=["_parsed_dt", "_orig_order"], errors="ignore")
    return out


def build_classification_features(df, top_coins=None, top_k=15):
    """Build causal, leak-free features for Profitability classification (excludes Close and IDs)."""
    out = sort_chronologically(df)
    dt = out["_parsed_dt"]

    if "Coin" in out.columns:
        g_coin = out.groupby("Coin", sort=False)
        for w in (7, 14, 30):
            col = f"MA_{w}"
            if col not in out.columns:
                out[col] = g_coin["Execution Price"].transform(lambda s: s.rolling(w, min_periods=1).mean())
        out["price_return_1"] = (
            g_coin["Execution Price"].pct_change(1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        )
        out["rolling_vol_7"] = (
            out.groupby("Coin", sort=False)["price_return_1"]
            .transform(lambda s: s.rolling(7, min_periods=2).std())
            .fillna(0.0)
        )
        out["vol_usd_ma7"] = g_coin["Size USD"].transform(lambda s: s.rolling(7, min_periods=1).mean())
        out["coin_dt_diff_sec"] = g_coin["_parsed_dt"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0)
    else:
        for w in (7, 14, 30):
            out[f"MA_{w}"] = out["Execution Price"].rolling(w, min_periods=1).mean()
        out["price_return_1"] = out["Execution Price"].pct_change(1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        out["rolling_vol_7"] = out["price_return_1"].rolling(7, min_periods=2).std().fillna(0.0)
        out["vol_usd_ma7"] = out["Size USD"].rolling(7, min_periods=1).mean()
        out["coin_dt_diff_sec"] = 0.0

    out["ma_diff_7_14"] = (out["MA_7"] - out["MA_14"]) / (out["MA_14"] + 1e-8)
    out["ma_diff_7_30"] = (out["MA_7"] - out["MA_30"]) / (out["MA_30"] + 1e-8)
    out["price_to_ma7"] = (out["Execution Price"] - out["MA_7"]) / (out["MA_7"] + 1e-8)
    out["vol_ratio_7"] = out["Size USD"] / (out["vol_usd_ma7"] + 1e-8)

    out["log_size_usd"] = np.log1p(out["Size USD"].clip(lower=0))
    out["log_size_tokens"] = np.log1p(out["Size Tokens"].clip(lower=0))
    out["fee_ratio"] = out["Fee"] / (out["Size USD"] + 1e-8)
    out["abs_start_pos"] = out["Start Position"].abs()
    out["pos_to_size_ratio"] = out["abs_start_pos"] / (out["Size Tokens"] + 1e-8)
    out["dt_diff_sec"] = dt.diff().dt.total_seconds().fillna(0.0).clip(lower=0.0)
    out["hour"] = dt.dt.hour.astype(int)
    out["dayofweek"] = dt.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["Crossed_int"] = out["Crossed"].astype(int)

    if top_coins is None:
        top_coins = out["Coin"].value_counts().head(top_k).index.tolist()
    out["Coin_grouped"] = np.where(out["Coin"].isin(top_coins), out["Coin"], "OTHER")
    out["Side"] = out["Side"].astype(str)
    out["Direction"] = out["Direction"].astype(str)

    return out, list(top_coins)


def build_btc_daily_dataset(df, coin="BTC"):
    """Build causal daily BTC dataset with an explicit 1-day-ahead future Execution Price target."""
    if "Coin" not in df.columns:
        raise ValueError("Expected 'Coin' column in dataset.")
    btc = df[df["Coin"] == coin].copy()
    if btc.empty:
        raise ValueError(f"No rows found for Coin == '{coin}'.")

    btc["_parsed_dt"] = parse_timestamps(btc)
    btc = btc.dropna(subset=["_parsed_dt"]).sort_values("_parsed_dt")

    daily = (
        btc.set_index("_parsed_dt")
        .resample("1D")
        .agg(
            open_price=("Execution Price", "first"),
            high_price=("Execution Price", "max"),
            low_price=("Execution Price", "min"),
            close_price=("Execution Price", "last"),
            volume_usd=("Size USD", "sum"),
            volume_tokens=("Size Tokens", "sum"),
            trade_count=("Execution Price", "count"),
        )
        .dropna(subset=["close_price"])
    )

    daily["ret_1d"] = daily["close_price"].pct_change(1)
    daily["ret_3d"] = daily["close_price"].pct_change(3)
    daily["ret_7d"] = daily["close_price"].pct_change(7)
    daily["ma_7"] = daily["close_price"].rolling(7, min_periods=3).mean()
    daily["ma_14"] = daily["close_price"].rolling(14, min_periods=5).mean()
    daily["ma_30"] = daily["close_price"].rolling(30, min_periods=10).mean()
    daily["vol_7d"] = daily["ret_1d"].rolling(7, min_periods=3).std()
    daily["ma7_diff"] = (daily["close_price"] - daily["ma_7"]) / daily["ma_7"]
    daily["ma14_diff"] = (daily["close_price"] - daily["ma_14"]) / daily["ma_14"]
    daily["ma30_diff"] = (daily["close_price"] - daily["ma_30"]) / daily["ma_30"]
    daily["hl_spread"] = (daily["high_price"] - daily["low_price"]) / daily["close_price"]
    daily["vol_ma7"] = daily["volume_usd"].rolling(7, min_periods=3).mean()
    daily["vol_ratio_7d"] = daily["volume_usd"] / (daily["vol_ma7"] + 1e-8)
    daily["log_volume_usd"] = np.log1p(daily["volume_usd"].clip(lower=0))

    daily["target_next_close"] = daily["close_price"].shift(-1)
    daily["target_next_return"] = (daily["target_next_close"] - daily["close_price"]) / daily["close_price"]
    daily["gap_days"] = (daily.index.to_series().shift(-1) - daily.index).dt.days

    # Keep only genuinely consecutive 1-calendar-day transitions (horizon = 1 day)
    consecutive = daily[daily["gap_days"] == 1].dropna(
        subset=BTC_REGRESSION_FEATURES + ["target_next_close", "target_next_return"]
    ).copy()
    consecutive.index.name = "Date"
    return consecutive


def compute_execution_fee_usd(df):
    """Convert execution Fee to USD (Spot Buy fees are charged in base tokens; others in USD)."""
    is_spot_buy = df["Direction"] == "Buy"
    return np.where(is_spot_buy, df["Fee"] * df["Execution Price"], df["Fee"])


def reconstruct_completed_trade_cycles(df, pos_tol=1e-6, break_tol=1e-3):
    """Reconstruct zero-to-zero completed round-trip position cycles with entry-time features."""
    work = sort_chronologically(df)
    dt = work["_parsed_dt"]
    if "Coin" in work.columns:
        g_coin = work.groupby("Coin", sort=False)
        for w in (7, 14, 30):
            col = f"MA_{w}"
            if col not in work.columns:
                work[col] = g_coin["Execution Price"].transform(lambda s: s.rolling(w, min_periods=1).mean())
        work["ret_1"] = g_coin["Execution Price"].pct_change(1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        work["ret_5"] = g_coin["Execution Price"].pct_change(5).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        work["vol_7"] = (
            work.groupby("Coin", sort=False)["ret_1"].transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
        )
        work["vol_usd_ma7"] = g_coin["Size USD"].transform(lambda s: s.rolling(7, min_periods=1).mean())
        work["coin_dt_diff_sec"] = g_coin["_parsed_dt"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0)
    else:
        for w in (7, 14, 30):
            work[f"MA_{w}"] = work["Execution Price"].rolling(w, min_periods=1).mean()
        work["ret_1"] = work["Execution Price"].pct_change(1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        work["ret_5"] = work["Execution Price"].pct_change(5).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        work["vol_7"] = work["ret_1"].rolling(7, min_periods=2).std().fillna(0.0)
        work["vol_usd_ma7"] = work["Size USD"].rolling(7, min_periods=1).mean()
        work["coin_dt_diff_sec"] = 0.0

    work["ma_diff_7_14"] = (work["MA_7"] - work["MA_14"]) / (work["MA_14"] + 1e-8)
    work["ma_diff_7_30"] = (work["MA_7"] - work["MA_30"]) / (work["MA_30"] + 1e-8)
    work["price_to_ma7"] = (work["Execution Price"] - work["MA_7"]) / (work["MA_7"] + 1e-8)
    work["vol_ratio_7"] = work["Size USD"] / (work["vol_usd_ma7"] + 1e-8)

    work["is_spot_buy"] = work["Direction"] == "Buy"
    work["fee_usd"] = compute_execution_fee_usd(work)
    work["signed_delta"] = np.where(
        work["is_spot_buy"],
        work["Size Tokens"] - work["Fee"],
        np.where(work["Side"] == "BUY", work["Size Tokens"], -work["Size Tokens"]),
    )
    work["end_pos"] = work["Start Position"] + work["signed_delta"]

    ordered = work.sort_values(["Account", "Coin", "_parsed_dt", "_orig_order"], kind="mergesort").reset_index(drop=True)

    cycles = []
    audit = {
        "total_fills": int(len(ordered)),
        "clean_cycle_fills": 0,
        "excluded_open_at_end_fills": 0,
        "excluded_started_nonzero_fills": 0,
        "excluded_continuity_break_fills": 0,
        "excluded_reversal_fills": 0,
        "continuity_break_events": 0,
    }

    for (acc, coin), g in ordered.groupby(["Account", "Coin"], sort=False):
        g = g.reset_index(drop=True)
        in_cycle = False
        start_idx = None
        has_break = False
        prev_end = 0.0

        for i in range(len(g)):
            row = g.iloc[i]
            sp = float(row["Start Position"])
            ep = float(row["end_pos"])
            d = str(row["Direction"])

            if not in_cycle:
                if abs(sp) < pos_tol and abs(ep) > pos_tol:
                    in_cycle = True
                    start_idx = i
                    has_break = False
                elif abs(sp) >= pos_tol:
                    audit["excluded_started_nonzero_fills"] += 1
            else:
                if abs(sp - prev_end) > break_tol:
                    has_break = True
                    audit["continuity_break_events"] += 1

                is_reversal = d in ("Long > Short", "Short > Long") or (prev_end * ep < -1e-9)
                is_closed_zero = abs(ep) < pos_tol

                if is_closed_zero or is_reversal:
                    sub = g.iloc[start_idx : i + 1]
                    if has_break:
                        audit["excluded_continuity_break_fills"] += len(sub)
                    elif is_reversal and not is_closed_zero:
                        audit["excluded_reversal_fills"] += len(sub)
                    else:
                        r0 = sub.iloc[0]
                        init_order = sub[sub["Order ID"] == r0["Order ID"]]
                        init_usd = float(init_order["Size USD"].sum())
                        gross_pnl = float(sub["Close"].sum())
                        total_fee = float(sub["fee_usd"].sum())
                        net_pnl = gross_pnl - total_fee
                        audit["clean_cycle_fills"] += len(sub)

                        cycles.append(
                            {
                                "entry_dt": r0["_parsed_dt"],
                                "exit_dt": sub["_parsed_dt"].iloc[-1],
                                "Coin": coin,
                                "Side": str(r0["Side"]),
                                "Direction": str(r0["Direction"]),
                                "is_perp": int(str(r0["Direction"]) in PERP_DIRECTIONS),
                                "Crossed": int(bool(r0["Crossed"])),
                                "entry_price": float(r0["Execution Price"]),
                                "log_init_order_usd": float(np.log1p(max(init_usd, 0.0))),
                                "init_order_fills": int(len(init_order)),
                                "entry_fee_bps": float(r0["fee_usd"] / (r0["Size USD"] + 1e-8) * 1e4),
                                "ma_diff_7_14": float(r0["ma_diff_7_14"]),
                                "ma_diff_7_30": float(r0["ma_diff_7_30"]),
                                "price_to_ma7": float(r0["price_to_ma7"]),
                                "ret_1": float(r0["ret_1"]),
                                "ret_5": float(r0["ret_5"]),
                                "vol_7": float(r0["vol_7"]),
                                "vol_ratio_7": float(r0["vol_ratio_7"]),
                                "coin_dt_diff_sec": float(r0["coin_dt_diff_sec"]),
                                "hour": int(r0["_parsed_dt"].hour),
                                "dayofweek": int(r0["_parsed_dt"].dayofweek),
                                "is_weekend": int(r0["_parsed_dt"].dayofweek >= 5),
                                "n_fills": int(len(sub)),
                                "gross_pnl": gross_pnl,
                                "total_fee_usd": total_fee,
                                "net_pnl": net_pnl,
                                "Net_Profitable": int(net_pnl > 0.0),
                            }
                        )
                    in_cycle = False
                    start_idx = None
            prev_end = ep

        if in_cycle and start_idx is not None:
            audit["excluded_open_at_end_fills"] += len(g) - start_idx

    cycles_df = (
        pd.DataFrame(cycles)
        .sort_values(["entry_dt", "exit_dt"], kind="mergesort")
        .reset_index(drop=True)
    )
    audit["reconstructed_cycles"] = int(len(cycles_df))
    return cycles_df, audit
