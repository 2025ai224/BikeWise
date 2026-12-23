
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, BadZipFile

import requests


def extract_data():
    project_folder = Path(__file__).resolve().parent.parent
    raw_folder = project_folder / "data" / "raw"

    raw_folder.mkdir(parents=True, exist_ok=True)

    dataset_url = (
        "https://archive.ics.uci.edu/static/public/275/"
        "bike+sharing+dataset.zip"
    )

    print("Downloading Bike Sharing Dataset...")

    try:
        response = requests.get(dataset_url, timeout=30)
        response.raise_for_status()

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"Dataset download failed: {error}"
        ) from error

    try:
        with ZipFile(BytesIO(response.content)) as zip_file:

            # Find hour.csv regardless of its internal folder
            csv_file = next(
                (
                    name for name in zip_file.namelist()
                    if Path(name).name.lower() == "hour.csv"
                ),
                None
            )

            if csv_file is None:
                raise FileNotFoundError(
                    "hour.csv was not found inside the downloaded ZIP file."
                )

            output_file = raw_folder / "hour.csv"

            with zip_file.open(csv_file) as source_file:
                with open(output_file, "wb") as destination_file:
                    destination_file.write(source_file.read())

    except BadZipFile as error:
        raise RuntimeError(
            "The downloaded file is not a valid ZIP archive."
        ) from error

    except OSError as error:
        raise RuntimeError(
            f"File operation failed: {error}"
        ) from error

    print(f"Dataset extracted successfully: {output_file}")


if __name__ == "__main__":
    extract_data()
