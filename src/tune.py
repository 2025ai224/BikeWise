import json
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch
import torch.nn as nn

from dotenv import load_dotenv
from sklearn.metrics import mean_squared_error

from src.data_loader import create_data_loaders
from src.model import BikeDemandModel, device


EXPERIMENT_NAME = (
    "/Users/2025ai224@student.uet.edu.pk/"
    "BikeWise-Optuna-Experiments"
)

EPOCHS = 30
BATCH_SIZE = 64


def objective(trial):

    # Same random start for every trial, so the comparison is fair
    torch.manual_seed(42)

    # Test data is not used during tuning
    train_loader, val_loader, _, y_scaler = create_data_loaders(BATCH_SIZE)

    # Optuna selects hyperparameters
    hidden_size = trial.suggest_int(
        "hidden_size", 16, 64, step=16
    )

    learning_rate = trial.suggest_float(
        "learning_rate", 0.0001, 0.01, log=True
    )

    model = BikeDemandModel(
        input_size=train_loader.dataset.X.shape[1],
        hidden_size=hidden_size
    ).to(device)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_rmse = float("inf")

    for epoch in range(EPOCHS):

        # Train on every batch
        model.train()

        for features, target in train_loader:

            features = features.to(device)
            target = target.to(device)

            predictions = model(features)
            loss = loss_function(predictions, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Predict the validation data
        model.eval()

        predicted = []
        actual = []

        with torch.no_grad():
            for features, target in val_loader:
                predicted.append(model(features.to(device)).cpu())
                actual.append(target)

        # Convert scaled values back into rental counts
        predicted = y_scaler.inverse_transform(
            torch.cat(predicted).numpy()
        )

        actual = y_scaler.inverse_transform(
            torch.cat(actual).numpy()
        )

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        # Keep the best epoch of this trial
        if rmse < best_rmse:
            best_rmse = float(rmse)

    # Record this trial in Databricks MLflow
    with mlflow.start_run(
        run_name=f"trial-{trial.number}",
        nested=True
    ):

        mlflow.log_params(trial.params)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)

        mlflow.log_metric(
            "validation_rmse",
            best_rmse
        )

    return best_rmse


def tune_model():

    project_folder = Path(__file__).resolve().parent.parent

    # Load Databricks host and token from .env
    load_dotenv(project_folder / ".env")

    # Connect MLflow to Databricks
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("Connected to Databricks MLflow!")
    print(f"Experiment: {EXPERIMENT_NAME}")

    # Create Optuna study
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    study.optimize(objective, n_trials=20)

    # Save best parameters and trial results locally
    output_folder = (
        project_folder / "artifacts" / "optuna"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    best_params_file = output_folder / "best_params.json"

    with open(best_params_file, "w") as file:
        json.dump(study.best_params, file, indent=4)

    trials_file = output_folder / "trials.csv"

    study.trials_dataframe().to_csv(
        trials_file, index=False
    )

    print("\n===== Optuna Results =====")
    print("Best hyperparameters:")
    print(study.best_params)

    print(
        f"Best validation RMSE: {study.best_value:.2f} rentals"
    )

    print(f"Best parameters saved: {best_params_file}")
    print(f"Trial results saved: {trials_file}")


if __name__ == "__main__":
    tune_model()