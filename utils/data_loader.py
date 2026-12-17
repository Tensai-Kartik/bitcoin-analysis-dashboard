import os
import pandas as pd


def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_processed_data(filename="processed_data.csv"):
    """Load processed trade dataset from csv_files/."""
    data_path = os.path.join(get_project_root(), "csv_files", filename)
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}")
    return pd.read_csv(data_path)
