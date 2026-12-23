import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch

from dotenv import load_dotenv

from src.data_loader import load_processed_data
from src.model import BikeDemandModel


# Which test record to predict (change it to try another one)
RECORD_NUMBER = 100


def load_tuned_model(input_size, hidden_size=48):

    model = BikeDemandModel(input_size, hidden_size)

    return model


def predict_demand(model, input_data):

    model.eval()

    input_tensor = torch.tensor(
        input_data,
        dtype=torch.float32
    )

    with torch.no_grad():
        prediction = model(input_tensor)

    return prediction.item()


def load_mlflow_model():

    project_folder = Path(__file__).resolve().parent.parent

    # Read the model address saved by train.py
    info_file = project_folder / "artifacts" / "mlflow_model.json"

    with open(info_file, "r") as file:
        model_info = json.load(file)

    # Host and token are read from the .env file
    load_dotenv(project_folder / ".env")
    mlflow.set_tracking_uri("databricks")

    print(f"Loading model: {model_info['model_uri']}")

    return mlflow.pytorch.load_model(model_info["model_uri"])


if __name__ == "__main__":

    # Load the final model from Databricks MLflow
    model = load_mlflow_model()

    # Take one record from the test data
    _, _, X_test, _, _, y_test, y_scaler = load_processed_data()

    features = X_test.iloc[[RECORD_NUMBER]].values
    target = y_test.iloc[RECORD_NUMBER]

    # Predict, then convert scaled values back into rental counts
    prediction = predict_demand(model, features)

    predicted = y_scaler.inverse_transform([[prediction]])[0][0]
    actual = y_scaler.inverse_transform([[target]])[0][0]

    print("\n===== Live Prediction from MLflow Model =====")
    print(f"Test record: {RECORD_NUMBER}")
    print(f"Actual: {actual:.0f} rentals")
    print(f"Predicted: {predicted:.0f} rentals")