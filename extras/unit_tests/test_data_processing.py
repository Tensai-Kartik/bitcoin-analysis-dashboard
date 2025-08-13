from utils.data_loader import load_processed_data

def test_load_processed_data():
    df = load_processed_data()
    assert not df.empty
