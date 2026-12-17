import json
import os
import joblib


def _get_outputs_dir():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "outputs")


def load_model_report(path=None):
    """Load the human-readable model evaluation report from outputs/model_report.txt."""
    report_path = path or os.path.join(_get_outputs_dir(), "model_report.txt")
    if not os.path.isfile(report_path):
        raise FileNotFoundError(f"Model report not found at: {report_path}")
    with open(report_path, "r", encoding="utf-8") as f:
        return f.read()


def load_evaluation_summary(path=None):
    """Load structured JSON evaluation metrics and metadata from outputs/evaluation_summary.json."""
    json_path = path or os.path.join(_get_outputs_dir(), "evaluation_summary.json")
    if not os.path.isfile(json_path):
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_saved_model(filename="profitability_xgb_model.joblib"):
    """Load a persisted model artifact from outputs/ without retraining."""
    model_path = os.path.join(_get_outputs_dir(), filename)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Saved model not found at: {model_path}")
    return joblib.load(model_path)


def load_btc_forecast_data(path=None):
    """Load unseen-test BTC price predictions vs actual and persistence baseline."""
    csv_path = path or os.path.join(_get_outputs_dir(), "btc_price_test_predictions.csv")
    if not os.path.isfile(csv_path):
        return None
    import pandas as pd
    df = pd.read_csv(csv_path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def load_validated_evaluation_summary(path=None):
    """Load validated trade-cycle & walk-forward evaluation JSON from outputs/."""
    json_path = path or os.path.join(_get_outputs_dir(), "validated_evaluation_summary.json")
    if not os.path.isfile(json_path):
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_validated_model_report(path=None):
    """Load validated methodology report text from outputs/validated_model_report.txt."""
    report_path = path or os.path.join(_get_outputs_dir(), "validated_model_report.txt")
    if not os.path.isfile(report_path):
        return None
    with open(report_path, "r", encoding="utf-8") as f:
        return f.read()
