
from pathlib import Path

import pandas as pd

from src.validate import validate_data


def transform_data():
    # Get the project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Load validated dataset
    bike_df = validate_data()

    # Remove unnecessary and leakage columns
    columns_to_drop = [
        "instant",
        "dteday",
        "casual",
        "registered"
    ]

    processed_df = bike_df.drop(columns=columns_to_drop)

    # Display transformation information
    print("Dataset transformation successful!")
    print(f"Original columns: {len(bike_df.columns)}")
    print(f"Processed columns: {len(processed_df.columns)}")

    return processed_df


if __name__ == "__main__":
    transform_data()
