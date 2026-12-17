from utils.model_utils import (
    load_btc_forecast_data,
    load_evaluation_summary,
    load_model_report,
    load_saved_model,
    load_validated_evaluation_summary,
    load_validated_model_report,
)


def test_model_report_exists():
    report = load_model_report()
    assert isinstance(report, str)
    assert len(report) > 0
    assert "XGBoost" in report


def test_evaluation_summary_and_saved_models():
    summary = load_evaluation_summary()
    assert isinstance(summary, dict)
    assert "classification_model" in summary
    assert "regression_model" in summary

    clf_artifact = load_saved_model("profitability_xgb_model.joblib")
    assert "pipeline" in clf_artifact

    reg_artifact = load_saved_model("btc_price_xgb_model.joblib")
    assert "model" in reg_artifact

    forecast_df = load_btc_forecast_data()
    assert forecast_df is not None and not forecast_df.empty


def test_validated_pipeline_artifacts_and_chronology():
    val_summary = load_validated_evaluation_summary()
    assert isinstance(val_summary, dict)
    vc = val_summary["validated_classification"]
    assert vc["training_set_size"] == 3022
    assert vc["test_set_size"] == 756
    assert vc["train_date_range"].split(" to ")[1] <= vc["test_date_range"].split(" to ")[0]
    assert vc["shap_verification"]["leakage_or_id_features_present"] is False

    vr = val_summary["regression_walk_forward"]
    assert len(vr["walk_forward_folds"]) == 4

    val_clf = load_saved_model("validated_trade_clf_model.joblib")
    assert "pipeline" in val_clf

    val_rep = load_validated_model_report()
    assert isinstance(val_rep, str) and len(val_rep) > 0
