
from pathlib import Path

from src.transform import transform_data


def load_data():
    # Get the project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Create processed data folder
    processed_folder = project_folder / "data" / "processed"
    processed_folder.mkdir(parents=True, exist_ok=True)

    # Get transformed dataset
    processed_data = transform_data()

    # Save processed dataset
    output_file = processed_folder / "bike_processed.csv"

    try:
        processed_data.to_csv(output_file, index=False)

    except OSError as error:
        raise RuntimeError(
            f"Could not save processed dataset: {error}"
        ) from error

    print("Dataset loading successful!")
    print(f"Processed dataset saved at: {output_file}")


if __name__ == "__main__":
    load_data()
