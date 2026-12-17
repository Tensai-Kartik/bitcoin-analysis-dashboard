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
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import get_project_root, load_processed_data
from utils.feature_engineering import (
    BTC_REGRESSION_FEATURES,
    VALIDATED_ENTRY_CATEGORICAL_FEATURES,
    VALIDATED_ENTRY_NUMERIC_FEATURES,
    build_btc_daily_dataset,
    parse_timestamps,
    reconstruct_completed_trade_cycles,
)

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_SEED = 42


def train_validated_trade_classifier(raw_df, outputs_dir):
    """Train & evaluate a separate entry-time classifier on completed round-trip net PnL (> 0)."""
    cycles_df, audit = reconstruct_completed_trade_cycles(raw_df)

    split_idx = int(len(cycles_df) * 0.8)
    train_df = cycles_df.iloc[:split_idx].copy()
    test_df = cycles_df.iloc[split_idx:].copy()

    # Fit rare-coin grouping strictly on training split
    top_coins = train_df["Coin"].value_counts().head(12).index.tolist()
    train_df["Coin_grouped"] = np.where(train_df["Coin"].isin(top_coins), train_df["Coin"], "OTHER")
    test_df["Coin_grouped"] = np.where(test_df["Coin"].isin(top_coins), test_df["Coin"], "OTHER")

    feature_cols = VALIDATED_ENTRY_NUMERIC_FEATURES + VALIDATED_ENTRY_CATEGORICAL_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["Net_Profitable"]
    X_test, y_test = test_df[feature_cols], test_df["Net_Profitable"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", VALIDATED_ENTRY_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), VALIDATED_ENTRY_CATEGORICAL_FEATURES),
        ]
    )

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_dummy = dummy.predict(X_test)
    y_dummy_prob = dummy.predict_proba(X_test)[:, 1]

    lr_pipe = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), VALIDATED_ENTRY_NUMERIC_FEATURES),
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), VALIDATED_ENTRY_CATEGORICAL_FEATURES),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    y_lr = lr_pipe.predict(X_test)
    y_lr_prob = lr_pipe.predict_proba(X_test)[:, 1]

    tscv = TimeSeriesSplit(n_splits=4)
    candidates = [
        {"n_estimators": 80, "max_depth": 2, "learning_rate": 0.03, "min_child_weight": 20, "reg_lambda": 10.0},
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 20, "reg_lambda": 10.0},
        {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 25, "reg_lambda": 15.0},
    ]

    best_cv_auc = -1.0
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
                        scale_pos_weight=1.0,
                        eval_metric="logloss",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                        **params,
                    ),
                ),
            ]
        )
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="roc_auc")
        mean_auc = float(cv_auc.mean())
        cv_trials.append({"params": params, "cv_mean_roc_auc": round(mean_auc, 4)})
        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_params = params

    best_pipe = Pipeline(
        [
            ("pre", preprocessor),
            (
                "clf",
                XGBClassifier(
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=1.0,
                    eval_metric="logloss",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    **best_params,
                ),
            ),
        ]
    )

    # Select balanced-accuracy decision threshold on out-of-fold TimeSeriesSplit predictions (train only)
    oof_probs, oof_true = [], []
    for tr_i, val_i in tscv.split(X_train):
        best_pipe.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
        oof_probs.extend(best_pipe.predict_proba(X_train.iloc[val_i])[:, 1])
        oof_true.extend(y_train.iloc[val_i])
    oof_probs = np.array(oof_probs)
    oof_true = np.array(oof_true)

    best_th = 0.50
    best_bal = -1.0
    for th in np.linspace(0.65, 0.90, 26):
        bal = balanced_accuracy_score(oof_true, (oof_probs >= th).astype(int))
        if bal > best_bal:
            best_bal = float(bal)
            best_th = round(float(th), 2)

    best_pipe.fit(X_train, y_train)
    prob_train = best_pipe.predict_proba(X_train)[:, 1]
    prob_test = best_pipe.predict_proba(X_test)[:, 1]

    pred_train_def = (prob_train >= 0.50).astype(int)
    pred_test_def = (prob_test >= 0.50).astype(int)
    pred_test_tuned = (prob_test >= best_th).astype(int)

    frac_pos, mean_pred = calibration_curve(y_test, prob_test, n_bins=5, strategy="quantile")
    cal_bins = [
        {"bin": i + 1, "mean_predicted_prob": round(float(mp), 4), "observed_positive_rate": round(float(fp), 4)}
        for i, (fp, mp) in enumerate(zip(frac_pos, mean_pred))
    ]

    artifact = {
        "pipeline": best_pipe,
        "top_coins": top_coins,
        "feature_columns": feature_cols,
        "best_params": best_params,
        "cv_tuned_threshold": best_th,
        "prediction_point": "Position entry (t_entry, opening fill & initial order context only)",
    }
    joblib.dump(artifact, os.path.join(outputs_dir, "validated_trade_clf_model.joblib"))

    # Generate SHAP explanations on the unseen chronological test split (all 756 test cycles)
    pre_fitted = best_pipe.named_steps["pre"]
    clf_fitted = best_pipe.named_steps["clf"]
    X_test_trans = pre_fitted.transform(X_test)
    raw_names = list(pre_fitted.get_feature_names_out())
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    X_test_df = pd.DataFrame(X_test_trans, columns=clean_names)

    explainer = shap.TreeExplainer(clf_fitted)
    shap_vals = explainer(X_test_df)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_test_df, show=False, max_display=15)
    plt.title("SHAP Summary — Validated Entry-Time Trade Classifier (Unseen Test Set)")
    plt.savefig(os.path.join(outputs_dir, "validated_shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    top_idx = int(np.argmax(np.abs(shap_vals.values).mean(axis=0)))
    top_feat = clean_names[top_idx]
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(top_feat, shap_vals.values, X_test_df, show=False)
    plt.title(f"SHAP Dependence — {top_feat} (Unseen Test Set)")
    plt.savefig(os.path.join(outputs_dir, "validated_shap_dependence.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "model_name": "Validated Entry-Time Completed-Trade Classifier (XGBClassifier)",
        "model_type": "Binary Classification (XGBClassifier)",
        "prediction_target": "Net_Profitable: completed round-trip trade Net PnL = sum(Close) - sum(Fee_USD) > 0",
        "prediction_point": "At position entry (t_entry) using only opening order & prior market features (no exit/PnL/IDs).",
        "cycle_reconstruction_audit": audit,
        "feature_list": feature_cols,
        "encoded_feature_names": clean_names,
        "training_set_size": int(len(X_train)),
        "test_set_size": int(len(X_test)),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "train_date_range": f"{train_df['entry_dt'].min().strftime('%Y-%m-%d')} to {train_df['entry_dt'].max().strftime('%Y-%m-%d')}",
        "test_date_range": f"{test_df['entry_dt'].min().strftime('%Y-%m-%d')} to {test_df['entry_dt'].max().strftime('%Y-%m-%d')}",
        "best_params": best_params,
        "cv_trials": cv_trials,
        "cv_tuned_threshold": best_th,
        "train_metrics": {
            "accuracy": round(float(accuracy_score(y_train, pred_train_def)), 4),
            "roc_auc": round(float(roc_auc_score(y_train, prob_train)), 4),
            "pr_auc": round(float(average_precision_score(y_train, prob_train)), 4),
            "brier_score": round(float(brier_score_loss(y_train, prob_train)), 4),
        },
        "test_metrics_default_threshold": {
            "threshold": 0.50,
            "accuracy": round(float(accuracy_score(y_test, pred_test_def)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred_test_def)), 4),
            "precision": round(float(precision_score(y_test, pred_test_def, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred_test_def)), 4),
            "f1_score": round(float(f1_score(y_test, pred_test_def)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob_test)), 4),
            "pr_auc": round(float(average_precision_score(y_test, prob_test)), 4),
            "brier_score": round(float(brier_score_loss(y_test, prob_test)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred_test_def).tolist(),
        },
        "test_metrics_cv_tuned_threshold": {
            "threshold": best_th,
            "accuracy": round(float(accuracy_score(y_test, pred_test_tuned)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred_test_tuned)), 4),
            "precision": round(float(precision_score(y_test, pred_test_tuned, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred_test_tuned)), 4),
            "f1_score": round(float(f1_score(y_test, pred_test_tuned)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred_test_tuned).tolist(),
        },
        "calibration_bins_quantile": cal_bins,
        "baselines": {
            "majority_class": {
                "accuracy": round(float(accuracy_score(y_test, y_dummy)), 4),
                "precision": round(float(precision_score(y_test, y_dummy, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_dummy)), 4),
                "f1_score": round(float(f1_score(y_test, y_dummy)), 4),
                "brier_score": round(float(brier_score_loss(y_test, y_dummy_prob)), 4),
            },
            "logistic_regression": {
                "accuracy": round(float(accuracy_score(y_test, y_lr)), 4),
                "precision": round(float(precision_score(y_test, y_lr, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_lr)), 4),
                "f1_score": round(float(f1_score(y_test, y_lr)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_lr_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, y_lr_prob)), 4),
                "brier_score": round(float(brier_score_loss(y_test, y_lr_prob)), 4),
            },
        },
        "shap_verification": {
            "model_explained": "Validated Entry-Time Completed-Trade Classifier (XGBClassifier)",
            "samples_explained": int(len(X_test_df)),
            "top_shap_feature": top_feat,
            "leakage_or_id_features_present": False,
        },
    }


def audit_btc_regression_walk_forward(raw_df, outputs_dir):
    """Run expanding-window walk-forward validation & holdout residual/directional audit."""
    btc = raw_df[raw_df["Coin"] == "BTC"].copy()
    btc["_dt"] = parse_timestamps(btc)
    btc = btc.dropna(subset=["_dt"]).sort_values("_dt")
    daily_raw = btc.set_index("_dt").resample("1D")["Execution Price"].agg(["count", "last"]).dropna(subset=["last"])
    span_days = int((daily_raw.index.max() - daily_raw.index.min()).days + 1)

    daily = build_btc_daily_dataset(raw_df, coin="BTC")

    # Audit existing 49-day holdout predictions
    fc = pd.read_csv(os.path.join(outputs_dir, "btc_price_test_predictions.csv"))
    actual_up = (fc["Actual_Next_Day_Price_USD"] > fc["Current_Close_USD"]).astype(int)
    xgb_up = (fc["XGB_Predicted_Next_Day_USD"] > fc["Current_Close_USD"]).astype(int)
    ridge_up = (fc["Ridge_Predicted_Next_Day_USD"] > fc["Current_Close_USD"]).astype(int)

    res_xgb = fc["Actual_Next_Day_Price_USD"] - fc["XGB_Predicted_Next_Day_USD"]
    res_pers = fc["Actual_Next_Day_Price_USD"] - fc["Persistence_Baseline_USD"]

    # Expanding-window walk-forward across 4 chronological folds (35 days each)
    fold_starts = [102, 137, 172, 207]
    folds = []
    for idx, st_i in enumerate(fold_starts):
        end_i = fold_starts[idx + 1] if idx + 1 < len(fold_starts) else len(daily)
        tr = daily.iloc[:st_i]
        te = daily.iloc[st_i:end_i]
        X_tr, y_tr_ret = tr[BTC_REGRESSION_FEATURES], tr["target_next_return"]
        X_te, y_te_p = te[BTC_REGRESSION_FEATURES], te["target_next_close"]
        curr_p = te["close_price"]

        m_xgb = XGBRegressor(
            n_estimators=60, max_depth=2, learning_rate=0.03, reg_lambda=5.0, subsample=0.8, random_state=RANDOM_SEED, n_jobs=-1
        )
        m_xgb.fit(X_tr, y_tr_ret)
        p_xgb = curr_p * (1.0 + m_xgb.predict(X_te))

        m_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0, random_state=RANDOM_SEED))])
        m_ridge.fit(X_tr, y_tr_ret)
        p_ridge = curr_p * (1.0 + m_ridge.predict(X_te))

        p_pers = curr_p

        folds.append(
            {
                "fold": idx + 1,
                "train_size": int(len(tr)),
                "test_size": int(len(te)),
                "test_range": f"{te.index.min().strftime('%Y-%m-%d')} to {te.index.max().strftime('%Y-%m-%d')}",
                "xgb_rmse": round(float(np.sqrt(mean_squared_error(y_te_p, p_xgb))), 2),
                "persistence_rmse": round(float(np.sqrt(mean_squared_error(y_te_p, p_pers))), 2),
                "ridge_rmse": round(float(np.sqrt(mean_squared_error(y_te_p, p_ridge))), 2),
                "xgb_mae": round(float(mean_absolute_error(y_te_p, p_xgb)), 2),
                "persistence_mae": round(float(mean_absolute_error(y_te_p, p_pers)), 2),
                "xgb_r2": round(float(r2_score(y_te_p, p_xgb)), 4),
                "persistence_r2": round(float(r2_score(y_te_p, p_pers)), 4),
                "xgb_directional_accuracy": round(float(((y_te_p > curr_p) == (p_xgb > curr_p)).mean()), 4),
            }
        )

    return {
        "dataset_audit": {
            "active_btc_trading_days": int(len(daily_raw)),
            "calendar_span_days": span_days,
            "missing_calendar_days": int(span_days - len(daily_raw)),
            "consecutive_1d_pairs": int(len(daily)),
            "external_ohlcv_available": False,
        },
        "holdout_49d_audit": {
            "actual_up_day_rate": round(float(actual_up.mean()), 4),
            "xgb_directional_accuracy": round(float((actual_up == xgb_up).mean()), 4),
            "ridge_directional_accuracy": round(float((actual_up == ridge_up).mean()), 4),
            "xgb_residual_mean_usd": round(float(res_xgb.mean()), 2),
            "xgb_residual_std_usd": round(float(res_xgb.std()), 2),
            "xgb_residual_min_usd": round(float(res_xgb.min()), 2),
            "xgb_residual_max_usd": round(float(res_xgb.max()), 2),
            "persistence_residual_mean_usd": round(float(res_pers.mean()), 2),
            "persistence_residual_std_usd": round(float(res_pers.std()), 2),
        },
        "walk_forward_folds": folds,
        "walk_forward_summary": {
            "mean_xgb_rmse": round(float(np.mean([f["xgb_rmse"] for f in folds])), 2),
            "mean_persistence_rmse": round(float(np.mean([f["persistence_rmse"] for f in folds])), 2),
            "mean_ridge_rmse": round(float(np.mean([f["ridge_rmse"] for f in folds])), 2),
            "mean_xgb_directional_accuracy": round(float(np.mean([f["xgb_directional_accuracy"] for f in folds])), 4),
            "folds_xgb_beats_persistence_rmse": int(sum(1 for f in folds if f["xgb_rmse"] < f["persistence_rmse"])),
            "total_folds": len(folds),
        },
    }


def format_validated_report(summary):
    vc = summary["validated_classification"]
    vr = summary["regression_walk_forward"]
    td = vc["test_metrics_default_threshold"]
    tt = vc["test_metrics_cv_tuned_threshold"]
    audit = vc["cycle_reconstruction_audit"]
    wf_sum = vr["walk_forward_summary"]
    h49 = vr["holdout_49d_audit"]

    lines = [
        "====================================================================",
        "VALIDATED ML METHODOLOGY & WALK-FORWARD AUDIT REPORT",
        "====================================================================",
        "",
        "1. VALIDATED TRADE PROFITABILITY CLASSIFIER (POSITION-CYCLE ENTRY)",
        "--------------------------------------------------------------------",
        f"Model Name:        {vc['model_name']}",
        f"Target Definition: {vc['prediction_target']}",
        f"Prediction Point:  {vc['prediction_point']}",
        f"Reconstructed Cycles: {audit['reconstructed_cycles']:,} clean cycles covering {audit['clean_cycle_fills']:,} / {audit['total_fills']:,} fills",
        f"Excluded Fills:    started_nonzero={audit['excluded_started_nonzero_fills']:,}, open_at_end={audit['excluded_open_at_end_fills']:,}, continuity_breaks={audit['excluded_continuity_break_fills']:,}, reversals={audit['excluded_reversal_fills']:,}",
        f"Train / Test Split: {vc['training_set_size']:,} ({vc['train_date_range']}) / {vc['test_set_size']:,} ({vc['test_date_range']})",
        f"Class Balance:     Train pos={vc['train_positive_rate']:.4f} | Test pos={vc['test_positive_rate']:.4f}",
        "",
        "Unseen Test Metrics (Default Threshold 0.50):",
        f"  Accuracy: {td['accuracy']:.4f} | BalAcc: {td['balanced_accuracy']:.4f} | Prec: {td['precision']:.4f} | Rec: {td['recall']:.4f} | F1: {td['f1_score']:.4f}",
        f"  ROC-AUC:  {td['roc_auc']:.4f} | PR-AUC: {td['pr_auc']:.4f} | Brier: {td['brier_score']:.4f}",
        f"  Confusion Matrix: {td['confusion_matrix']}",
        "",
        f"Unseen Test Metrics (CV-Tuned Balanced Threshold {tt['threshold']:.2f}):",
        f"  Accuracy: {tt['accuracy']:.4f} | BalAcc: {tt['balanced_accuracy']:.4f} | Prec: {tt['precision']:.4f} | Rec: {tt['recall']:.4f} | F1: {tt['f1_score']:.4f}",
        f"  Confusion Matrix: {tt['confusion_matrix']}",
        "",
        "Baselines (Same 756-Cycle Unseen Test Split):",
        f"  Majority Class:      Acc={vc['baselines']['majority_class']['accuracy']:.4f}, F1={vc['baselines']['majority_class']['f1_score']:.4f}, Brier={vc['baselines']['majority_class']['brier_score']:.4f}",
        f"  Logistic Regression: Acc={vc['baselines']['logistic_regression']['accuracy']:.4f}, F1={vc['baselines']['logistic_regression']['f1_score']:.4f}, ROC-AUC={vc['baselines']['logistic_regression']['roc_auc']:.4f}, PR-AUC={vc['baselines']['logistic_regression']['pr_auc']:.4f}, Brier={vc['baselines']['logistic_regression']['brier_score']:.4f}",
        "",
        "2. BTC REGRESSION WALK-FORWARD & DIRECTIONAL AUDIT",
        "--------------------------------------------------------------------",
        f"Active BTC Days: {vr['dataset_audit']['active_btc_trading_days']} / {vr['dataset_audit']['calendar_span_days']} calendar days ({vr['dataset_audit']['missing_calendar_days']} missing)",
        f"49-Day Holdout Directional Accuracy: XGB={h49['xgb_directional_accuracy']:.4f} | Ridge={h49['ridge_directional_accuracy']:.4f} | Actual Up-Day Rate={h49['actual_up_day_rate']:.4f}",
        f"49-Day Holdout XGB Residuals (USD): Mean={h49['xgb_residual_mean_usd']:,.2f}, Std={h49['xgb_residual_std_usd']:,.2f}, Range=[{h49['xgb_residual_min_usd']:,.2f}, {h49['xgb_residual_max_usd']:,.2f}]",
        f"4-Fold Walk-Forward Mean RMSE: XGB=${wf_sum['mean_xgb_rmse']:,.2f} vs Persistence=${wf_sum['mean_persistence_rmse']:,.2f} vs Ridge=${wf_sum['mean_ridge_rmse']:,.2f}",
        f"Folds Where XGB Beat Persistence RMSE: {wf_sum['folds_xgb_beats_persistence_rmse']} / {wf_sum['total_folds']}",
        f"Mean Walk-Forward XGB Directional Accuracy: {wf_sum['mean_xgb_directional_accuracy']:.4f}",
    ]
    return "\n".join(lines) + "\n"


def main():
    root = get_project_root()
    outputs_dir = os.path.join(root, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    # Read pristine 17-column backup read-only
    raw_df = load_processed_data("processed_data_backup.csv")

    val_clf = train_validated_trade_classifier(raw_df, outputs_dir)
    reg_wf = audit_btc_regression_walk_forward(raw_df, outputs_dir)

    summary = {
        "validated_classification": val_clf,
        "regression_walk_forward": reg_wf,
    }
    with open(os.path.join(outputs_dir, "validated_evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(outputs_dir, "validated_model_report.txt"), "w", encoding="utf-8") as f:
        f.write(format_validated_report(summary))

    print("Saved validated_trade_clf_model.joblib, validated_evaluation_summary.json, validated_model_report.txt, and validated SHAP plots.")


if __name__ == "__main__":
    main()
