from pathlib import Path

import joblib
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader


class BikeDataset(Dataset):
    """Stores the features and target as tensors for PyTorch."""

    def __init__(self, X, y):
        self.X = torch.tensor(X.values, dtype=torch.float32)

        # view(-1, 1) changes the target shape from [N] to [N, 1]
        self.y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        # Total number of records
        return len(self.X)

    def __getitem__(self, index):
        # One record: (12 features, 1 target)
        return self.X[index], self.y[index]


def load_processed_data():

    # Get the project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Locate the processed dataset
    file_path = (
        project_folder
        / "data"
        / "processed"
        / "bike_processed.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run the ETL pipeline first."
        )

    # Read processed dataset
    bike_df = pd.read_csv(file_path)

    # Separate input features and target
    X = bike_df.drop(columns=["cnt"])
    y = bike_df["cnt"]

    # Split data by time: first 70% train, next 15% validation, last 15% test
    train_end = int(len(X) * 0.70)
    validation_end = int(len(X) * 0.85)

    X_train = X.iloc[:train_end]
    X_val = X.iloc[train_end:validation_end]
    X_test = X.iloc[validation_end:]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:validation_end]
    y_test = y.iloc[validation_end:]

    # Scale input features (fit on training data only)
    X_scaler = StandardScaler()

    X_train = pd.DataFrame(
        X_scaler.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index
    )

    X_val = pd.DataFrame(
        X_scaler.transform(X_val),
        columns=X.columns,
        index=X_val.index
    )

    X_test = pd.DataFrame(
        X_scaler.transform(X_test),
        columns=X.columns,
        index=X_test.index
    )

    # Save the input scaler AFTER fitting, the app needs it for predictions
    models_folder = project_folder / "models"
    models_folder.mkdir(parents=True, exist_ok=True)

    joblib.dump(X_scaler, models_folder / "input_scaler.pkl")

    # Scale target variable (fit on training data only)
    y_scaler = StandardScaler()

    y_train = pd.Series(
        y_scaler.fit_transform(y_train.to_frame()).ravel(),
        index=y_train.index
    )

    y_val = pd.Series(
        y_scaler.transform(y_val.to_frame()).ravel(),
        index=y_val.index
    )

    y_test = pd.Series(
        y_scaler.transform(y_test.to_frame()).ravel(),
        index=y_test.index
    )

    print("Data loading and scaling successful!")
    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Input features: {X_train.shape[1]}")

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_scaler
    )


def create_data_loaders(batch_size=64):

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_scaler
    ) = load_processed_data()

    # Shuffle only the training data
    train_loader = DataLoader(
        BikeDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        BikeDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        BikeDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader, y_scaler


if __name__ == "__main__":

    train_loader, val_loader, test_loader, y_scaler = create_data_loaders()

    # Check the tensor shapes of one batch
    features, target = next(iter(train_loader))

    print("\n===== One Training Batch =====")
    print(f"Features shape: {features.shape}")
    print(f"Target shape: {target.shape}")

    print("\n===== Batches =====")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Testing batches: {len(test_loader)}")