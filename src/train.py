import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn

from dotenv import load_dotenv

from src.data_loader import create_data_loaders
from src.evaluate import evaluate_model
from src.model import BikeDemandModel, device


EXPERIMENT_NAME = (
    "/Users/2025ai224@student.uet.edu.pk/"
    "BikeWise-Optuna-Experiments"
)

EPOCHS = 100
BATCH_SIZE = 64


def train_one_epoch(model, train_loader, loss_function, optimizer):

    model.train()
    total_loss = 0

    for features, target in train_loader:

        features = features.to(device)
        target = target.to(device)

        predictions = model(features)                  # 1. forward
        loss = loss_function(predictions, target)      # 2. loss

        optimizer.zero_grad()                          # 3. clear old gradients
        loss.backward()                                # 4. new gradients
        optimizer.step()                               # 5. update weights

        total_loss += loss.item() * len(features)

    # Average loss per record
    return total_loss / len(train_loader.dataset)


def validate(model, val_loader, loss_function):

    model.eval()
    total_loss = 0

    with torch.no_grad():
        for features, target in val_loader:
            features = features.to(device)
            target = target.to(device)
            predictions = model(features)
            loss = loss_function(predictions, target)
            total_loss += loss.item() * len(features)

    return total_loss / len(val_loader.dataset)


def get_results(model, dataset, y_scaler):

    model.eval()

    with torch.no_grad():
        predictions = model(dataset.X.to(device))

    # Convert scaled values back into rental counts
    actual = y_scaler.inverse_transform(dataset.y.numpy()).ravel()
    predicted = y_scaler.inverse_transform(predictions.cpu().numpy()).ravel()

    return evaluate_model(actual, predicted)


def train_model():

    project_folder = Path(__file__).resolve().parent.parent

    # Load best Optuna parameters
    params_file = project_folder / "artifacts" / "optuna" / "best_params.json"

    with open(params_file, "r") as file:
        best_params = json.load(file)

    print("Best Optuna Parameters:")
    print(best_params)

    # Same random start every time, so results can be repeated
    torch.manual_seed(42)

    # Load data in batches
    train_loader, val_loader, test_loader, y_scaler = create_data_loaders(
        BATCH_SIZE
    )

    # Create model, loss and optimizer
    model = BikeDemandModel(
        input_size=train_loader.dataset.X.shape[1],
        hidden_size=best_params["hidden_size"]
    ).to(device)

    print("Using", device)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=best_params["learning_rate"]
    )

    # Prepare folders
    models_folder = project_folder / "models"
    models_folder.mkdir(parents=True, exist_ok=True)

    plots_folder = project_folder / "artifacts" / "plots"
    plots_folder.mkdir(parents=True, exist_ok=True)

    model_path = models_folder / "tuned_model.pth"
    plot_path = plots_folder / "training_loss.png"

    # Train model
    train_losses = []
    val_losses = []
    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):

        train_loss = train_one_epoch(
            model, train_loader, loss_function, optimizer
        )
        val_loss = validate(model, val_loader, loss_function)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save the model only when validation loss improves
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), model_path)

        if epoch % 10 == 0:
            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Training Loss: {train_loss:.4f} "
                f"Validation Loss: {val_loss:.4f}"
            )

    print(f"\nBest epoch: {best_epoch} (Validation Loss: {best_loss:.4f})")

    # Go back to the best epoch
    model.load_state_dict(torch.load(model_path))
    joblib.dump(y_scaler, models_folder / "target_scaler.pkl")
    print("Best model and scaler saved successfully!")

    # Plot training and validation loss
    plt.figure(figsize=(8, 5))
    epochs = range(1, EPOCHS + 1)

    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.axvline(
        best_epoch, color="green", linestyle="--",
        label=f"Best epoch ({best_epoch})"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path)
    plt.close()

    print("Training loss graph saved successfully!")

    # Evaluate the best model
    print("\nValidation data:")
    val_mae, val_rmse, val_r2 = get_results(
        model, val_loader.dataset, y_scaler
    )

    print("\nTest data:")
    test_mae, test_rmse, test_r2 = get_results(
        model, test_loader.dataset, y_scaler
    )

    # Save the final model on the CPU, so it opens on every laptop
    model.to("cpu")

    # Record the final model in Databricks MLflow
    # Host and token are read from the .env file
    load_dotenv(project_folder / ".env")
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\nSaving final model in MLflow, please wait...")

    with mlflow.start_run(run_name="final-model") as run:

        mlflow.log_params(best_params)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("best_epoch", best_epoch)

        # Loss of every epoch
        for i in range(EPOCHS):
            mlflow.log_metrics(
                {
                    "train_loss": train_losses[i],
                    "val_loss": val_losses[i]
                },
                step=i + 1
            )

        mlflow.log_metrics({
            "validation_mae": val_mae,
            "validation_rmse": val_rmse,
            "validation_r2": val_r2,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "test_r2": test_r2
        })

        # Files: loss graph, both scalers and the model
        mlflow.log_artifact(plot_path)
        mlflow.log_artifact(models_folder / "input_scaler.pkl")
        mlflow.log_artifact(models_folder / "target_scaler.pkl")

        model_info = mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=val_loader.dataset.X[:5].numpy()
        )

    # Remember the model address, so it can be loaded again
    info_file = project_folder / "artifacts" / "mlflow_model.json"

    with open(info_file, "w") as file:
        json.dump(
            {
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri
            },
            file,
            indent=4
        )

    print("Final model logged in MLflow!")
    print(f"Model URI: {model_info.model_uri}")


if __name__ == "__main__":
    train_model()
