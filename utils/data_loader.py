import os
import pandas as pd

def load_processed_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  
    data_path = os.path.join(base_dir, 'csv_files', 'processed_data.csv')

    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}")

    return pd.read_csv(data_path)
