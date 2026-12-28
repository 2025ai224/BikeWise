
from src.extract import extract_data
from src.load import load_data


def main():
    print("\n===== BikeWise ETL Pipeline Started =====")

    print("\nStep 1: Extracting data...")
    extract_data()

    print("\nStep 2: Validating, transforming and loading data...")
    load_data()

    print("\n===== BikeWise ETL Pipeline Completed =====")


if __name__ == "__main__":
    main()

