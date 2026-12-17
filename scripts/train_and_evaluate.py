import json
import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import get_project_root, load_processed_data
from utils.feature_engineering import (
    BTC_REGRESSION_FEATURES,
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_NUMERIC_FEATURES,
    add_moving_averages,
    build_btc_daily_dataset,
    build_classification_features,
    parse_timestamps,
)

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_SEED = 42


def verify_legacy_pipeline(raw_df):
    """Reproduce the legacy notebook pipeline on original columns to document leakage."""
    df = raw_df.copy()
    cat_cols = ["Account", "Coin", "Side", "Timestamp IST", "Direction", "Transaction Hash"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
    X = df.drop(["Profitability"], axis=1)
    y = df["Profitability"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )
    legacy_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    legacy_model.fit(X_train, y_train)
    y_pred = legacy_model.predict(X_test)
    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
    }


def train_profitability_classifier(df_features, outputs_dir):
    """Train and evaluate leak-free XGBClassifier chronologically on trade Profitability."""
    split_idx = int(len(df_features) * 0.8)
    train_raw = df_features.iloc[:split_idx].copy()
    top_coins = train_raw["Coin"].value_counts().head(15).index.tolist()

    df_eng, top_coins = build_classification_features(df_features, top_coins=top_coins)
    feature_cols = CLASSIFICATION_NUMERIC_FEATURES + CLASSIFICATION_CATEGORICAL_FEATURES

    train_df = df_eng.iloc[:split_idx].copy()
    test_df = df_eng.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df["Profitability"]
    X_test, y_test = test_df[feature_cols], test_df["Profitability"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", CLASSIFICATION_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CLASSIFICATION_CATEGORICAL_FEATURES),
        ]
    )

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_dummy = dummy.predict(X_test)

    lr_pipe = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), CLASSIFICATION_NUMERIC_FEATURES),
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CLASSIFICATION_CATEGORICAL_FEATURES),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    y_lr = lr_pipe.predict(X_test)
    y_lr_prob = lr_pipe.predict_proba(X_test)[:, 1]

    spw_full = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    tscv = TimeSeriesSplit(n_splits=3)
    candidates = [
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "scale_pos_weight": 1.0, "reg_lambda": 2.0, "min_child_weight": 5},
        {"n_estimators": 250, "max_depth": 5, "learning_rate": 0.05, "scale_pos_weight": 1.75, "reg_lambda": 2.0, "min_child_weight": 5},
        {"n_estimators": 250, "max_depth": 5, "learning_rate": 0.05, "scale_pos_weight": 2.25, "reg_lambda": 2.0, "min_child_weight": 5},
        {"n_estimators": 250, "max_depth": 5, "learning_rate": 0.05, "scale_pos_weight": round(spw_full, 2), "reg_lambda": 2.0, "min_child_weight": 5},
    ]

    best_cv_f1 = -1.0
    best_params = None
    cv_trials = []
    for params in candidates:
        pipe = Pipeline(
            [
                ("pre", preprocessor),
                (
                    "clf",
                    XGBClassifier(
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                        **params,
                    ),
                ),
            ]
        )
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="f1")
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="accuracy")
        mean_f1 = float(cv_f1.mean())
        mean_acc = float(cv_acc.mean())
        cv_trials.append({"params": params, "cv_mean_f1": round(mean_f1, 4), "cv_mean_accuracy": round(mean_acc, 4)})
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_params = params

    best_pipe = Pipeline(
        [
            ("pre", preprocessor),
            (
                "clf",
                XGBClassifier(
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    **best_params,
                ),
            ),
        ]
    )
    best_pipe.fit(X_train, y_train)

    y_train_pred = best_pipe.predict(X_train)
    y_test_pred = best_pipe.predict(X_test)
    y_test_prob = best_pipe.predict_proba(X_test)[:, 1]

    model_artifact = {
        "pipeline": best_pipe,
        "top_coins": top_coins,
        "feature_columns": feature_cols,
        "best_params": best_params,
    }
    joblib.dump(model_artifact, os.path.join(outputs_dir, "profitability_xgb_model.joblib"))

    # Generate SHAP plots from the trained leak-free XGBoost classifier on test sample
    pre_fitted = best_pipe.named_steps["pre"]
    clf_fitted = best_pipe.named_steps["clf"]
    sample_n = min(2000, len(X_test))
    X_sample = X_test.iloc[-sample_n:]
    X_sample_trans = pre_fitted.transform(X_sample)
    feature_names = list(pre_fitted.get_feature_names_out())
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    X_sample_df = pd.DataFrame(X_sample_trans, columns=clean_names)

    explainer = shap.TreeExplainer(clf_fitted)
    shap_vals = explainer(X_sample_df)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_sample_df, show=False, max_display=15)
    plt.title("SHAP Summary — Leak-Free XGBoost Profitability Classifier")
    plt.savefig(os.path.join(outputs_dir, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    top_feat = "Execution Price" if "Execution Price" in X_sample_df.columns else clean_names[0]
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(top_feat, shap_vals.values, X_sample_df, show=False)
    plt.title(f"SHAP Dependence — {top_feat}")
    plt.savefig(os.path.join(outputs_dir, "shap_dependence.png"), dpi=150, bbox_inches="tight")
    plt.close()

    train_dt = parse_timestamps(train_df)
    test_dt = parse_timestamps(test_df)

    return {
        "model_name": "XGBoost Profitability Classifier (Leak-Free)",
        "model_type": "Binary Classification (XGBClassifier)",
        "prediction_target": "Profitability (existing column: 1 vs 0)",
        "feature_list": feature_cols,
        "encoded_feature_count": len(clean_names),
        "training_set_size": int(len(X_train)),
        "test_set_size": int(len(X_test)),
        "train_date_range": f"{train_dt.min().strftime('%Y-%m-%d')} to {train_dt.max().strftime('%Y-%m-%d')}",
        "test_date_range": f"{test_dt.min().strftime('%Y-%m-%d')} to {test_dt.max().strftime('%Y-%m-%d')}",
        "methodology": "Chronological 80/20 split; 3-fold TimeSeriesSplit CV on training split; excluded Close (Closed PnL leakage) and identifiers (Account, Transaction Hash, Order ID, Trade ID, Timestamp).",
        "best_params": best_params,
        "cv_trials": cv_trials,
        "train_metrics": {
            "accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4),
            "precision": round(float(precision_score(y_train, y_train_pred)), 4),
            "recall": round(float(recall_score(y_train, y_train_pred)), 4),
            "f1_score": round(float(f1_score(y_train, y_train_pred)), 4),
        },
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
            "precision": round(float(precision_score(y_test, y_test_pred)), 4),
            "recall": round(float(recall_score(y_test, y_test_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_test_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_test_prob)), 4),
        },
        "baselines": {
            "majority_class": {
                "accuracy": round(float(accuracy_score(y_test, y_dummy)), 4),
                "precision": round(float(precision_score(y_test, y_dummy, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_dummy, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_dummy, zero_division=0)), 4),
            },
            "logistic_regression": {
                "accuracy": round(float(accuracy_score(y_test, y_lr)), 4),
                "precision": round(float(precision_score(y_test, y_lr)), 4),
                "recall": round(float(recall_score(y_test, y_lr)), 4),
                "f1_score": round(float(f1_score(y_test, y_lr)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_lr_prob)), 4),
            },
        },
        "limitations": [
            "The existing Profitability column in processed_data.csv was originally defined as (Close > Close.shift(1)) on Closed PnL rather than true net trade profit (Close > 0).",
            "Opening trades (Open Long, Open Short, Buy) always have Close == 0.0, so direction strongly influences the label.",
            "Class imbalance (~75.2% class 0 vs ~24.8% class 1) requires scale_pos_weight tuning to balance precision and recall.",
        ],
    }


def train_btc_price_regressor(df_raw, outputs_dir):
    """Train and evaluate a separate chronological 1-day-ahead BTC Execution Price model."""
    daily = build_btc_daily_dataset(df_raw, coin="BTC")
    split_idx = int(len(daily) * 0.8)
    train_df = daily.iloc[:split_idx].copy()
    test_df = daily.iloc[split_idx:].copy()

    X_train = train_df[BTC_REGRESSION_FEATURES]
    y_train_ret = train_df["target_next_return"]
    X_test = test_df[BTC_REGRESSION_FEATURES]
    y_test_price = test_df["target_next_close"]
    curr_test_price = test_df["close_price"]

    # Tune XGBRegressor predicting 1-day return using TimeSeriesSplit on train only
    tscv = TimeSeriesSplit(n_splits=3)
    candidates = [
        {"n_estimators": 60, "max_depth": 2, "learning_rate": 0.03, "reg_lambda": 5.0, "subsample": 0.8},
        {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.03, "reg_lambda": 10.0, "subsample": 0.8},
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 10.0, "subsample": 0.8},
    ]

    best_cv_rmse = float("inf")
    best_params = None
    for params in candidates:
        fold_rmses = []
        for tr_idx, val_idx in tscv.split(X_train):
            m = XGBRegressor(random_state=RANDOM_SEED, n_jobs=-1, **params)
            m.fit(X_train.iloc[tr_idx], y_train_ret.iloc[tr_idx])
            pred_ret = m.predict(X_train.iloc[val_idx])
            pred_p = train_df["close_price"].iloc[val_idx] * (1.0 + pred_ret)
            true_p = train_df["target_next_close"].iloc[val_idx]
            fold_rmses.append(float(np.sqrt(mean_squared_error(true_p, pred_p))))
        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_params = params

    xgb_reg = XGBRegressor(random_state=RANDOM_SEED, n_jobs=-1, **best_params)
    xgb_reg.fit(X_train, y_train_ret)

    train_pred_price = train_df["close_price"] * (1.0 + xgb_reg.predict(X_train))
    test_pred_price = curr_test_price * (1.0 + xgb_reg.predict(X_test))

    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0, random_state=RANDOM_SEED))])
    ridge_pipe.fit(X_train, y_train_ret)
    ridge_test_price = curr_test_price * (1.0 + ridge_pipe.predict(X_test))

    persistence_pred = curr_test_price

    joblib.dump(
        {"model": xgb_reg, "features": BTC_REGRESSION_FEATURES, "best_params": best_params},
        os.path.join(outputs_dir, "btc_price_xgb_model.joblib"),
    )

    pred_out = pd.DataFrame(
        {
            "Date": test_df.index,
            "Current_Close_USD": curr_test_price.values,
            "Actual_Next_Day_Price_USD": y_test_price.values,
            "XGB_Predicted_Next_Day_USD": test_pred_price.values,
            "Ridge_Predicted_Next_Day_USD": ridge_test_price.values,
            "Persistence_Baseline_USD": persistence_pred.values,
        }
    )
    pred_out.to_csv(os.path.join(outputs_dir, "btc_price_test_predictions.csv"), index=False)

    return {
        "model_name": "XGBoost BTC 1-Day Price Regressor (Return-Based)",
        "model_type": "Time-Series Regression (XGBRegressor predicting 1-day return -> next-day BTC Execution Price)",
        "prediction_target": "Next-calendar-day BTC closing Execution Price (USD)",
        "prediction_horizon": "1 day ahead (consecutive daily BTC trading days)",
        "feature_list": BTC_REGRESSION_FEATURES,
        "training_set_size": int(len(train_df)),
        "test_set_size": int(len(test_df)),
        "train_date_range": f"{train_df.index.min().strftime('%Y-%m-%d')} to {train_df.index.max().strftime('%Y-%m-%d')}",
        "test_date_range": f"{test_df.index.min().strftime('%Y-%m-%d')} to {test_df.index.max().strftime('%Y-%m-%d')}",
        "methodology": "Filtered Coin == 'BTC', resampled to daily trade bars, kept genuinely consecutive 1-day pairs, split chronologically 80/20, tuned via 3-fold TimeSeriesSplit on train set.",
        "best_params": best_params,
        "train_metrics": {
            "rmse": round(float(np.sqrt(mean_squared_error(train_df["target_next_close"], train_pred_price))), 2),
            "mae": round(float(mean_absolute_error(train_df["target_next_close"], train_pred_price)), 2),
            "r2": round(float(r2_score(train_df["target_next_close"], train_pred_price)), 4),
        },
        "test_metrics": {
            "rmse": round(float(np.sqrt(mean_squared_error(y_test_price, test_pred_price))), 2),
            "mae": round(float(mean_absolute_error(y_test_price, test_pred_price)), 2),
            "r2": round(float(r2_score(y_test_price, test_pred_price)), 4),
        },
        "baselines": {
            "persistence_last_price": {
                "rmse": round(float(np.sqrt(mean_squared_error(y_test_price, persistence_pred))), 2),
                "mae": round(float(mean_absolute_error(y_test_price, persistence_pred)), 2),
                "r2": round(float(r2_score(y_test_price, persistence_pred)), 4),
            },
            "ridge_regression": {
                "rmse": round(float(np.sqrt(mean_squared_error(y_test_price, ridge_test_price))), 2),
                "mae": round(float(mean_absolute_error(y_test_price, ridge_test_price)), 2),
                "r2": round(float(r2_score(y_test_price, ridge_test_price)), 4),
            },
        },
        "limitations": [
            "Dataset contains only 26,064 BTC fills from 32 Hyperliquid accounts spanning 286 active days out of 514 calendar days (with multi-day gaps up to 55 days), yielding 242 consecutive 1-day transitions (49 unseen test days).",
            "Daily prices reflect execution prices of these 32 accounts rather than continuous market-wide OHLCV exchange candles.",
            "Short-horizon BTC prices closely follow a random walk, so ML performance stays near the persistence baseline (y_hat[t+1] = Price[t]).",
            "Reliable production forecasting requires continuous market OHLCV feeds, order-book depth, perpetual funding rates, open interest, and external sentiment/macro series (e.g., actual Fear & Greed Index).",
        ],
    }


def format_text_report(summary):
    clf = summary["classification_model"]
    reg = summary["regression_model"]
    leg = summary["legacy_audit"]

    lines = [
        "====================================================================",
        "BITCOIN ANALYSIS DASHBOARD - MODEL EVALUATION REPORT",
        "====================================================================",
        "",
        "1. TRADE PROFITABILITY CLASSIFICATION MODEL (PRIMARY EXISTING TASK)",
        "--------------------------------------------------------------------",
        f"Model Name:         {clf['model_name']}",
        f"Model Type:         {clf['model_type']}",
        f"Prediction Target:  {clf['prediction_target']}",
        f"Training-set Size:  {clf['training_set_size']:,} ({clf['train_date_range']})",
        f"Test-set Size:      {clf['test_set_size']:,} ({clf['test_date_range']})",
        f"Methodology:        {clf['methodology']}",
        f"Best Hyperparams:   {clf['best_params']}",
        f"Features ({len(clf['feature_list'])}):      {', '.join(clf['feature_list'])}",
        "",
        "Unseen Chronological Test Metrics:",
        f"  Accuracy:   {clf['test_metrics']['accuracy']:.4f}",
        f"  Precision:  {clf['test_metrics']['precision']:.4f}",
        f"  Recall:     {clf['test_metrics']['recall']:.4f}",
        f"  F1 Score:   {clf['test_metrics']['f1_score']:.4f}",
        f"  ROC-AUC:    {clf['test_metrics']['roc_auc']:.4f}",
        "",
        "Overfitting Check (Train Metrics):",
        f"  Train Accuracy: {clf['train_metrics']['accuracy']:.4f} | Train F1: {clf['train_metrics']['f1_score']:.4f}",
        "",
        "Baseline Comparisons (Same Chronological Test Split):",
        f"  Majority Class Baseline -> Accuracy: {clf['baselines']['majority_class']['accuracy']:.4f}, Precision: {clf['baselines']['majority_class']['precision']:.4f}, Recall: {clf['baselines']['majority_class']['recall']:.4f}, F1: {clf['baselines']['majority_class']['f1_score']:.4f}",
        f"  Logistic Regression     -> Accuracy: {clf['baselines']['logistic_regression']['accuracy']:.4f}, Precision: {clf['baselines']['logistic_regression']['precision']:.4f}, Recall: {clf['baselines']['logistic_regression']['recall']:.4f}, F1: {clf['baselines']['logistic_regression']['f1_score']:.4f}, ROC-AUC: {clf['baselines']['logistic_regression']['roc_auc']:.4f}",
        "",
        "Legacy Pipeline Audit (Reproduced Prior Result with Target Leakage):",
        f"  Legacy XGBClassifier (included Close PnL + IDs + random 80/20 split, test={leg['test_size']:,}):",
        f"  Accuracy: {leg['accuracy']:.3f}, Precision: {leg['precision']:.3f}, Recall: {leg['recall']:.3f}, F1 Score: {leg['f1_score']:.3f}",
        "",
        "Limitations (Classification):",
    ]
    for lim in clf["limitations"]:
        lines.append(f"  - {lim}")

    lines.extend(
        [
            "",
            "2. BITCOIN 1-DAY PRICE PREDICTION MODEL (SEPARATE REGRESSION PIPELINE)",
            "--------------------------------------------------------------------",
            f"Model Name:          {reg['model_name']}",
            f"Model Type:          {reg['model_type']}",
            f"Prediction Target:   {reg['prediction_target']}",
            f"Prediction Horizon:  {reg['prediction_horizon']}",
            f"Training-set Size:   {reg['training_set_size']} consecutive days ({reg['train_date_range']})",
            f"Test-set Size:       {reg['test_set_size']} consecutive days ({reg['test_date_range']})",
            f"Methodology:         {reg['methodology']}",
            f"Best Hyperparams:    {reg['best_params']}",
            f"Features ({len(reg['feature_list'])}):       {', '.join(reg['feature_list'])}",
            "",
            "Unseen Chronological Test Metrics:",
            f"  RMSE:      ${reg['test_metrics']['rmse']:,.2f}",
            f"  MAE:       ${reg['test_metrics']['mae']:,.2f}",
            f"  R2 Score:  {reg['test_metrics']['r2']:.4f}",
            "",
            "Overfitting Check (Train Metrics):",
            f"  Train RMSE: ${reg['train_metrics']['rmse']:,.2f} | Train MAE: ${reg['train_metrics']['mae']:,.2f} | Train R2: {reg['train_metrics']['r2']:.4f}",
            "",
            "Baseline Comparisons (Same Unseen 49-Day Test Split):",
            f"  Persistence (y_hat[t+1] = Price[t]) -> RMSE: ${reg['baselines']['persistence_last_price']['rmse']:,.2f}, MAE: ${reg['baselines']['persistence_last_price']['mae']:,.2f}, R2: {reg['baselines']['persistence_last_price']['r2']:.4f}",
            f"  Ridge Regression (return-based)     -> RMSE: ${reg['baselines']['ridge_regression']['rmse']:,.2f}, MAE: ${reg['baselines']['ridge_regression']['mae']:,.2f}, R2: {reg['baselines']['ridge_regression']['r2']:.4f}",
            "",
            "Limitations (BTC Price Regression):",
        ]
    )
    for lim in reg["limitations"]:
        lines.append(f"  - {lim}")

    return "\n".join(lines) + "\n"


def main():
    root = get_project_root()
    outputs_dir = os.path.join(root, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    backup_path = os.path.join(root, "csv_files", "processed_data_backup.csv")
    source_file = "processed_data_backup.csv" if os.path.isfile(backup_path) else "processed_data.csv"
    raw_df = load_processed_data(source_file)

    print(f"Loaded {source_file} with shape {raw_df.shape}")
    legacy_audit = verify_legacy_pipeline(raw_df)
    print("Legacy audit:", legacy_audit)

    # Update processed_data.csv with chronologically sorted causal Execution Price MAs
    df_ma = add_moving_averages(raw_df, windows=(7, 14, 30), price_col="Execution Price", group_col="Coin")
    df_ma.to_csv(os.path.join(root, "csv_files", "processed_data.csv"), index=False)
    print(f"Updated processed_data.csv with causal MA_7, MA_14, MA_30: {df_ma.shape}")

    clf_summary = train_profitability_classifier(df_ma, outputs_dir)
    print("Classification test metrics:", clf_summary["test_metrics"])

    reg_summary = train_btc_price_regressor(raw_df, outputs_dir)
    print("BTC Regression test metrics:", reg_summary["test_metrics"])

    summary = {
        "dataset": {
            "source_records": int(len(raw_df)),
            "unique_accounts": int(raw_df["Account"].nunique()),
            "unique_coins": int(raw_df["Coin"].nunique()),
            "btc_records": int((raw_df["Coin"] == "BTC").sum()),
            "fear_greed_available": False,
        },
        "legacy_audit": legacy_audit,
        "classification_model": clf_summary,
        "regression_model": reg_summary,
    }

    with open(os.path.join(outputs_dir, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_text = format_text_report(summary)
    with open(os.path.join(outputs_dir, "model_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    print("Saved evaluation_summary.json, model_report.txt, and .joblib models in outputs/")


if __name__ == "__main__":
    main()
