
from pathlib import Path

import pandas as pd


def validate_data():
    # Get the project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Locate the raw dataset
    raw_folder = project_folder / "data" / "raw"
    file_path = raw_folder / "hour.csv"

    # Check whether the dataset exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}. Run extraction first."
        )

    try:
        # Read the CSV file
        bike_df = pd.read_csv(file_path)

    except pd.errors.EmptyDataError as error:
        raise ValueError("The dataset file is empty.") from error

    except pd.errors.ParserError as error:
        raise ValueError("The dataset CSV format is invalid.") from error

    # Check whether the dataset contains records
    if bike_df.empty:
        raise ValueError("The dataset contains no records.")

    # Required columns
    required_columns = [
        "instant",
        "dteday",
        "season",
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "casual",
        "registered",
        "cnt"
    ]

    # Check for missing columns
    missing_columns = [
        column for column in required_columns
        if column not in bike_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check for missing values
    missing_values = bike_df.isnull().sum()

    if missing_values.sum() > 0:
        raise ValueError(
            f"Dataset contains missing values:\n{missing_values}"
        )

    # Check for duplicate records
    if bike_df.duplicated().any():
        raise ValueError("Dataset contains duplicate records.")

    # Check whether the target column is numeric
    if not pd.api.types.is_numeric_dtype(bike_df["cnt"]):
        raise ValueError("Target column 'cnt' must be numeric.")

    # Check whether rental counts are valid
    if (bike_df["cnt"] < 0).any():
        raise ValueError("Rental counts cannot be negative.")

    print("Dataset validation successful!")
    print(f"Total records: {len(bike_df)}")
    print(f"Total columns: {len(bike_df.columns)}")

    return bike_df


if __name__ == "__main__":
    validate_data()
