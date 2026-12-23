import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluate import evaluate_model


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_FOLDER / "artifacts"

PARAMS_PATH = ARTIFACTS / "optuna" / "best_params.json"
TRIALS_PATH = ARTIFACTS / "optuna" / "trials.csv"
PREDICTIONS_PATH = ARTIFACTS / "test_predictions.csv"
COMPARISON_PATH = ARTIFACTS / "model_comparison.csv"
MLFLOW_PATH = ARTIFACTS / "mlflow_model.json"
LOSS_PLOT_PATH = ARTIFACTS / "plots" / "training_loss.png"

GREEN = "#2FA08A"
GOLD = "#D98A1C"


def find(file_name, pattern):
    """Read one value from a project file, so nothing is typed by hand here."""

    text = (PROJECT_FOLDER / file_name).read_text(encoding="utf-8")
    return re.search(pattern, text).group(1)


def read_json(path):
    with open(path, "r") as file:
        return json.load(file)


def show_results_tab():

    predictions_df = pd.read_csv(PREDICTIONS_PATH)

    mae, rmse, r2 = evaluate_model(
        predictions_df["Actual"], predictions_df["Predicted"]
    )

    st.subheader(
        f"On hours it never saw, the model misses by {mae:.0f} bikes on average"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Test MAE", f"{mae:.2f}", border=True,
                help="Average size of the mistake, in bikes")
    col2.metric("Test RMSE", f"{rmse:.2f}", border=True,
                help="Like MAE, but big mistakes count more")
    col3.metric("Test R²", f"{r2:.4f}", border=True,
                help="1 is perfect, 0 is no better than the average")

    # One week is 168 hours
    weeks = len(predictions_df) // 168
    week = st.slider("Week of the test data", 1, weeks, 1)

    start = (week - 1) * 168
    week_df = predictions_df.iloc[start:start + 168].reset_index(drop=True)
    week_df.index.name = "Hour of the week"

    st.line_chart(
        week_df[["Actual", "Predicted"]],
        color=[GREEN, GOLD],
        y_label="Bikes rented",
        height=340
    )

    st.subheader("Compared with other models")
    st.write("Validation data. A shorter bar is a better model.")

    comparison = pd.read_csv(COMPARISON_PATH)

    # Shorter name, so it fits next to the bar
    comparison["Model"] = comparison["Model"].replace(
        "Optuna Tuned PyTorch", "BikeWise"
    )

    st.bar_chart(
        comparison, x="Model", y="RMSE", color=GREEN,
        horizontal=True, sort="RMSE", height=280
    )
    st.dataframe(comparison.round(2), hide_index=True, width="stretch")


def show_training_tab():

    hidden_size = read_json(PARAMS_PATH)["hidden_size"]

    # Batch size, number of inputs and split points come from the project files
    batch = find("src/train.py", r"BATCH_SIZE = (\d+)")
    bike_df = pd.read_csv(PROJECT_FOLDER / "data" / "processed" / "bike_processed.csv")
    inputs = bike_df.shape[1] - 1

    train_end = int(len(bike_df) * float(find("src/data_loader.py", r"train_end = int\(len\(X\) \* ([\d.]+)\)")))
    val_end = int(len(bike_df) * float(find("src/data_loader.py", r"validation_end = int\(len\(X\) \* ([\d.]+)\)")))
    sizes = [train_end, val_end - train_end, len(bike_df) - val_end]

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Where overfitting starts")
        st.image(str(LOSS_PLOT_PATH), width="stretch")
        st.write(
            "After the green line, training loss stays low but validation "
            "loss climbs. BikeWise keeps the model from the green line."
        )

    with right:
        st.subheader("One batch through the model")

        shapes = pd.DataFrame({
            "Layer": [
                "Input", f"Linear({inputs}, {hidden_size})",
                "ReLU", f"Linear({hidden_size}, 1)"
            ],
            "Output shape": [
                f"[{batch}, {inputs}]", f"[{batch}, {hidden_size}]",
                f"[{batch}, {hidden_size}]", f"[{batch}, 1]"
            ]
        })
        st.dataframe(shapes, hide_index=True, width="stretch")

        weights = (inputs * hidden_size + hidden_size) + (hidden_size + 1)
        st.write(f"The model has {weights:,} weights and biases.")

        st.subheader("Data split by time")

        split = pd.DataFrame({
            "Part": ["Training", "Validation", "Test"],
            "Records": [f"{size:,}" for size in sizes],
            "Share": [f"{size / len(bike_df):.0%}" for size in sizes],
            "Used for": [
                "Learning", "Choosing the best version", "Final check"
            ]
        })
        st.dataframe(split, hide_index=True, width="stretch")


def show_tuning_tab():

    trials = pd.read_csv(TRIALS_PATH)
    best = trials.loc[trials["value"].idxmin()]

    st.subheader(
        f"{len(trials)} trials, and trial {int(best['number'])} was the best"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Best validation RMSE", f"{best['value']:.2f}", border=True)
    col2.metric("Best hidden size", int(best["params_hidden_size"]), border=True)
    col3.metric(
        "Best learning rate", f"{best['params_learning_rate']:.5f}", border=True
    )

    chart_df = pd.DataFrame({
        "Trial": trials["number"],
        "Validation RMSE": trials["value"],
        "Result": [
            "The best trial" if number == best["number"] else "Other trials"
            for number in trials["number"]
        ]
    })

    st.scatter_chart(
        chart_df, x="Trial", y="Validation RMSE", color="Result",
        size=90, height=320
    )

    # The ranges are read from src/tune.py
    low, high, step = re.search(
        r'"hidden_size", (\d+), (\d+), step=(\d+)',
        (PROJECT_FOLDER / "src" / "tune.py").read_text(encoding="utf-8")
    ).groups()
    lr_low, lr_high = re.search(
        r'"learning_rate", ([\d.]+), ([\d.]+), log=True',
        (PROJECT_FOLDER / "src" / "tune.py").read_text(encoding="utf-8")
    ).groups()

    ranges = pd.DataFrame({
        "Hyperparameter": ["hidden_size", "learning_rate"],
        "Range": [
            f"{low} to {high}, step {step}",
            f"{lr_low} to {lr_high}, log scale"
        ],
        "Best value": [
            str(int(best["params_hidden_size"])),
            f"{best['params_learning_rate']:.5f}"
        ]
    })
    st.dataframe(ranges, hide_index=True, width="stretch")

    st.write("All trials, best first")

    table = trials[
        ["number", "params_hidden_size", "params_learning_rate", "value"]
    ].sort_values("value")
    table.columns = ["Trial", "Hidden size", "Learning rate", "Validation RMSE"]
    table["Learning rate"] = table["Learning rate"].round(5)
    table["Validation RMSE"] = table["Validation RMSE"].round(2)

    st.dataframe(table, hide_index=True, width="stretch")


def show_mlflow_tab():

    info = read_json(MLFLOW_PATH)

    st.subheader("The final model in MLflow")
    st.write("Tracked on Databricks as the run final-model.")

    st.write("Run ID")
    st.code(info["run_id"], language=None)
    st.write("Model URI")
    st.code(info["model_uri"], language=None)

    logged = pd.DataFrame({
        "Logged": ["Parameters", "Metrics", "Artifacts", "Model"],
        "What it contains": [
            "hidden_size, learning_rate, epochs, batch_size, best_epoch",
            "Loss of every epoch, validation and test MAE, RMSE and R²",
            "Loss graph, input scaler and target scaler",
            "The trained PyTorch model, ready to load and predict"
        ]
    })
    st.dataframe(logged, hide_index=True, width="stretch")

    st.write("Load the model and make one prediction")
    st.code("python -m src.predict", language="bash")

    st.subheader("Saved files")

    purposes = {
        "models/tuned_model.pth": "Weights of the best epoch",
        "models/input_scaler.pkl": "Scales the 12 inputs",
        "models/target_scaler.pkl": "Turns the output back into bikes",
        "artifacts/optuna/best_params.json": "Best hyperparameters",
        "artifacts/optuna/trials.csv": "Every Optuna trial",
        "artifacts/plots/training_loss.png": "Training and validation loss",
        "artifacts/test_predictions.csv": "Actual and predicted test values",
        "artifacts/model_comparison.csv": "Scores of all five models",
        "artifacts/mlflow_model.json": "Address of the model in MLflow"
    }

    rows = []

    for name, purpose in purposes.items():
        path = PROJECT_FOLDER / name
        size = f"{path.stat().st_size / 1024:.1f} KB" if path.exists() else "Missing"
        rows.append({"File": name, "Purpose": purpose, "Size": size})

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show_performance_page():

    # Check that every result file is there
    needed = [
        PARAMS_PATH, TRIALS_PATH, PREDICTIONS_PATH,
        COMPARISON_PATH, MLFLOW_PATH, LOSS_PLOT_PATH
    ]
    missing = [path.name for path in needed if not path.exists()]

    if missing:
        st.error(
            f"Missing files: {', '.join(missing)}. Run src.tune, src.train, "
            "src.test_evaluation and src.compare_models."
        )
        return

    results, training, tuning, tracking = st.tabs(
        ["Results", "Training", "Tuning", "MLflow and files"]
    )

    with results:
        show_results_tab()

    with training:
        show_training_tab()

    with tuning:
        show_tuning_tab()

    with tracking:
        show_mlflow_tab()
