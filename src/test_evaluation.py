import pandas as pd
import json
import joblib
import torch

from pathlib import Path

from src.data_loader import load_processed_data
from src.predict import load_tuned_model
from src.evaluate import evaluate_model


def test_model():

    project_folder = Path(__file__).resolve().parent.parent

    # Load test data
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        _
    ) = load_processed_data()

    # Load best Optuna parameters
    params_file = project_folder / "artifacts" / "optuna" / "best_params.json"

    with open(params_file, "r") as file:
        best_params = json.load(file)

    hidden_size = best_params["hidden_size"]

    # Load saved model
    model = load_tuned_model(
        input_size=X_test.shape[1],
        hidden_size=hidden_size
    )

    model_path = project_folder / "models" / "tuned_model.pth"

    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )

    # Load saved target scaler
    scaler_path = project_folder / "models" / "target_scaler.pkl"
    y_scaler = joblib.load(scaler_path)

    # Convert test data into tensors
    X_test = torch.tensor(
        X_test.values,
        dtype=torch.float32
    )

    y_test = y_test.to_numpy().reshape(-1, 1)

    # Generate test predictions
    model.eval()

    with torch.no_grad():
        predictions = model(X_test).numpy()

    # Convert scaled values into actual rental counts
    actual = y_scaler.inverse_transform(y_test).ravel()

    predicted = y_scaler.inverse_transform(
        predictions
    ).ravel()

    print("\n===== Final Test Evaluation =====")
    evaluate_model(actual, predicted)

       # Display sample predictions
    print("\n===== Sample Predictions =====")

    for i in range(10):
        print(
            f"Actual: {actual[i]:.0f} rentals | "
            f"Predicted: {predicted[i]:.0f} rentals"
        )
        # Save test predictions to CSV
    results = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    output_file = (
        project_folder / "artifacts" / "test_predictions.csv"
    )

    results.to_csv(output_file, index=False)


    

    print(f"\nTest predictions saved: {output_file}")
    
if __name__ == "__main__":
    test_model()
