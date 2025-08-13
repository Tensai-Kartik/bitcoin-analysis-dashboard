from utils.model_utils import load_model_report

def test_model_report_exists():
    report = load_model_report()
    assert isinstance(report, str)
    assert len(report) > 0
