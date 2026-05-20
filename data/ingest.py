import pandas as pd
import os

# Dynamically find the path to facilities_main.csv
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "facilities_main.csv")

def get_table_as_pandas(table_name: str = "facilities_main") -> pd.DataFrame:
    """Reads the static CSV file into Pandas."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing data file at: {CSV_PATH}")
    return pd.read_csv(CSV_PATH)