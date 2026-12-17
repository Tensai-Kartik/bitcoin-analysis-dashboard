import json
import os
import pickle
import sys

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import get_project_root, load_processed_data
from utils.feature_engineering import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_NUMERIC_FEATURES,
    build_classification_features,
)


def main():
    root = get_project_root()
    exp_dir = os.path.join(root, "extras", "experiments")
    os.makedirs(exp_dir, exist_ok=True)

    df = load_processed_data()
    split_idx = int(len(df) * 0.8)
    df_eng, _ = build_classification_features(df)
    feature_cols = CLASSIFICATION_NUMERIC_FEATURES + CLASSIFICATION_CATEGORICAL_FEATURES

    X_train = df_eng.iloc[:split_idx][feature_cols]
    y_train = df_eng.iloc[:split_idx]["Profitability"]

    pre = ColumnTransformer(
        [
            ("num", "passthrough", CLASSIFICATION_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CLASSIFICATION_CATEGORICAL_FEATURES),
        ]
    )
    pipe = Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=5,
                    learning_rate=0.05,
                    scale_pos_weight=2.25,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    min_child_weight=5,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="accuracy")
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="f1")

    with open(os.path.join(exp_dir, "xgboost_cv_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_method": "TimeSeriesSplit(n_splits=5) on chronological training split",
                "cv_accuracy_scores": [float(s) for s in cv_scores],
                "mean_accuracy": float(cv_scores.mean()),
                "cv_f1_scores": [float(s) for s in cv_f1],
                "mean_f1": float(cv_f1.mean()),
            },
            f,
            indent=2,
        )

    pipe.fit(X_train, y_train)
    with open(os.path.join(exp_dir, "alternative_models.pkl"), "wb") as f:
        pickle.dump({"xgboost_leak_free": pipe}, f)

    print("Updated extras/experiments/xgboost_cv_results.json and alternative_models.pkl")


if __name__ == "__main__":
    main()
