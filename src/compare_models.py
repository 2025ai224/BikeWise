import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

from src.data_loader import BikeDataset, load_processed_data
from src.model import BikeDemandModel, device


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


def train_neural_model(model, train_loader, learning_rate):

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    model.train()

    for epoch in range(30):

        for features, target in train_loader:

            features = features.to(device)
            target = target.to(device)

            predictions = model(features)
            loss = loss_function(predictions, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def compare_models():

    (
        X_train, X_val, _,
        y_train, y_val, _,
        y_scaler
    ) = load_processed_data()

    actual = y_scaler.inverse_transform(
        y_val.to_numpy().reshape(-1, 1)
    ).ravel()

    results = []

    # 1. Baseline
    baseline_prediction = np.full(
        len(y_val), y_train.mean()
    )

    baseline_prediction = y_scaler.inverse_transform(
        baseline_prediction.reshape(-1, 1)
    ).ravel()

    results.append((
        "Baseline",
        calculate_metrics(actual, baseline_prediction)
    ))

    # 2. Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    prediction = linear_model.predict(X_val)

    prediction = y_scaler.inverse_transform(
        prediction.reshape(-1, 1)
    ).ravel()

    results.append((
        "Linear Regression",
        calculate_metrics(actual, prediction)
    ))

    # 3. Random Forest
    forest_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    forest_model.fit(X_train, y_train)

    prediction = forest_model.predict(X_val)

    prediction = y_scaler.inverse_transform(
        prediction.reshape(-1, 1)
    ).ravel()

    results.append((
        "Random Forest",
        calculate_metrics(actual, prediction)
    ))

    X_val_tensor = torch.tensor(
        X_val.values, dtype=torch.float32
    ).to(device)

    # 4. PyTorch model with default settings (not tuned)
    torch.manual_seed(42)

    train_loader = DataLoader(
        BikeDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    original_model = BikeDemandModel(
        input_size=X_train.shape[1]
    ).to(device)

    original_model = train_neural_model(
        original_model,
        train_loader,
        learning_rate=0.001
    )

    original_model.eval()

    with torch.no_grad():
        prediction = original_model(
            X_val_tensor
        ).cpu().numpy()

    prediction = y_scaler.inverse_transform(
        prediction
    ).ravel()

    results.append((
        "Untuned PyTorch",
        calculate_metrics(actual, prediction)
    ))

    # 5. Final Optuna-tuned model, already trained by train.py
    project_folder = Path(__file__).resolve().parent.parent

    params_file = (
        project_folder
        / "artifacts"
        / "optuna"
        / "best_params.json"
    )

    with open(params_file, "r") as file:
        best_params = json.load(file)

    tuned_model = BikeDemandModel(
        input_size=X_train.shape[1],
        hidden_size=best_params["hidden_size"]
    ).to(device)

    tuned_model.load_state_dict(
        torch.load(
            project_folder / "models" / "tuned_model.pth",
            map_location=device
        )
    )

    tuned_model.eval()

    with torch.no_grad():
        prediction = tuned_model(
            X_val_tensor
        ).cpu().numpy()

    prediction = y_scaler.inverse_transform(
        prediction
    ).ravel()

    results.append((
        "Optuna Tuned PyTorch",
        calculate_metrics(actual, prediction)
    ))

    # Create comparison table
    comparison = pd.DataFrame(
        [
            {
                "Model": name,
                "MAE": metrics[0],
                "RMSE": metrics[1],
                "R2": metrics[2]
            }
            for name, metrics in results
        ]
    )

    print("\n===== Model Comparison =====")
    print(
        comparison.to_string(
            index=False,
            float_format="%.2f"
        )
    )

    # Save comparison results
    output_folder = project_folder / "artifacts"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "model_comparison.csv"
    comparison.to_csv(output_file, index=False)

    print(f"\nComparison saved: {output_file}")


if __name__ == "__main__":
    compare_models()