from pathlib import Path
from textwrap import dedent

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from src.data_loader import BikeDataset
from src.evaluate import evaluate_model
from src.performance_page import (
    COMPARISON_PATH, LOSS_PLOT_PATH, MLFLOW_PATH, PARAMS_PATH, PREDICTIONS_PATH,
    TRIALS_PATH, find, read_json, show_mlflow_tab, show_results_tab, show_tuning_tab
)
from src.model import BikeDemandModel
from src.predict_page import load_dataset, load_model_assets
from src.viva_choices import show_choices
from src.viva_class import show_class_questions


PROJECT_FOLDER = Path(__file__).resolve().parent.parent

# These values are read from the project files
BATCH_SIZE = int(find("src/train.py", r"BATCH_SIZE = (\d+)"))
TRAIN_PART = float(find("src/data_loader.py", r"train_end = int\(len\(X\) \* ([\d.]+)\)"))
VALIDATION_PART = float(find("src/data_loader.py", r"validation_end = int\(len\(X\) \* ([\d.]+)\)"))


def show_code(file_name, first_line, last_line):
    """Show a part of a real project file, from first_line to last_line."""

    lines = (PROJECT_FOLDER / file_name).read_text(encoding="utf-8").splitlines()

    start = next(i for i, line in enumerate(lines) if first_line in line)
    end = next(i for i in range(start, len(lines)) if last_line in lines[i])

    st.caption(f"{file_name}, line {start + 1} to {end + 1}")
    st.code(
        dedent("\n".join(lines[start:end + 1])),
        language="python", wrap_lines=True
    )


def get_one_batch():
    """Return the final model and one real batch of training records."""

    bike_df = load_dataset()
    columns = [column for column in bike_df.columns if column != "cnt"]
    model, input_scaler, target_scaler = load_model_assets(len(columns))

    # The first part of the data is training data
    train_df = bike_df.iloc[:int(len(bike_df) * TRAIN_PART)]

    X = pd.DataFrame(input_scaler.transform(train_df[columns]), columns=columns)
    y = pd.Series(target_scaler.transform(train_df[["cnt"]]).ravel())

    loader = DataLoader(BikeDataset(X, y), batch_size=BATCH_SIZE, shuffle=True)
    features, target = next(iter(loader))

    return model, loader, features, target


# ---------- 1. Data and model ----------

def show_data_tab():

    model, loader, features, target = get_one_batch()
    total = len(load_dataset())

    st.subheader("Data split by time")

    train_end = int(total * TRAIN_PART)
    validation_end = int(total * VALIDATION_PART)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Training", f"{train_end:,}", border=True)
    col2.metric("Validation", f"{validation_end - train_end:,}", border=True)
    col3.metric("Test", f"{total - validation_end:,}", border=True)
    col4.metric(f"Batches of {BATCH_SIZE}", len(loader), border=True)

    st.subheader("One real batch, layer by layer")

    rows = [{"Layer": "Input batch", "Output shape": str(list(features.shape))}]
    x = features

    with torch.no_grad():
        for layer in model.network:
            x = layer(x)
            rows.append({"Layer": str(layer), "Output shape": str(list(x.shape))})

    rows.append({"Layer": "Target", "Output shape": str(list(target.shape))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Dataset")
        show_code("src/data_loader.py", "class BikeDataset", "return self.X[index]")

    with right:
        st.subheader("DataLoader")
        show_code("src/data_loader.py", "# Shuffle only the training data", "shuffle=True")
        st.subheader("Model")
        show_code("src/model.py", "class BikeDemandModel", "return self.network(x)")

    st.subheader("Loss function")
    show_code("src/train.py", "loss_function = nn.MSELoss()", "loss_function = nn.MSELoss()")

    with torch.no_grad():
        predictions = model(features)

    by_hand = ((predictions - target) ** 2).mean().item()
    by_torch = nn.MSELoss()(predictions, target).item()

    st.write(
        f"On this batch, the average of (prediction - target)² is {by_hand:.4f}. "
        f"nn.MSELoss gives {by_torch:.4f}."
    )


# ---------- 2. Training loop ----------

def show_loop_tab():

    st.subheader("Training: the five steps")
    show_code("src/train.py", "def train_one_epoch", "return total_loss")

    st.subheader("Validation: no learning here")
    show_code("src/train.py", "def validate", "return total_loss")

    _, _, features, target = get_one_batch()

    st.subheader("What happens without zero_grad()")
    st.write("The same batch goes backward three times, on a new model.")

    rows = []

    for name in ["With zero_grad()", "Without zero_grad()"]:

        torch.manual_seed(42)
        model = BikeDemandModel(
            input_size=features.shape[1],
            hidden_size=read_json(PARAMS_PATH)["hidden_size"]
        )
        row = {"": name}

        for step in range(1, 4):

            if name == "With zero_grad()":
                model.zero_grad()

            nn.MSELoss()(model(features), target).backward()

            size = model.network[0].weight.grad.norm().item()
            row[f"Gradient size, step {step}"] = round(size, 3)

        rows.append(row)

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("What no_grad() changes")

    normal = model(features)
    with torch.no_grad():
        without_gradients = model(features)

    st.dataframe(
        pd.DataFrame({
            "Prediction made": ["Normally", "Inside torch.no_grad()"],
            "Keeps data for gradients (requires_grad)": [
                str(normal.requires_grad), str(without_gradients.requires_grad)
            ]
        }),
        hide_index=True, width="stretch"
    )

    st.subheader("What eval() changes")
    st.write("The Dropout layer below is only an example. BikeWise has no Dropout.")

    dropout = nn.Dropout(0.5)
    ones = torch.ones(8)

    dropout.train()
    in_training = dropout(ones).tolist()
    dropout.eval()
    in_eval = dropout(ones).tolist()

    st.dataframe(
        pd.DataFrame({
            "Mode": ["train()", "eval()"],
            "Dropout output for eight 1s": [str(in_training), str(in_eval)]
        }),
        hide_index=True, width="stretch"
    )


# ---------- 3, 4 and 5 ----------

def show_tuning():

    show_tuning_tab()

    st.subheader("Where the ranges are set")
    show_code("src/tune.py", "# Optuna selects hyperparameters", "log=True")


def show_mlflow():

    show_mlflow_tab()

    st.subheader("How the model is logged")
    show_code("src/train.py", "with mlflow.start_run", "input_example")

    st.subheader("How it is loaded again")
    show_code("src/predict.py", "def load_mlflow_model", "return mlflow.pytorch.load_model")


def show_results():

    show_results_tab()

    st.subheader("Where overfitting starts")
    st.image(str(LOSS_PLOT_PATH), width=760)

    st.subheader("What the code does about it")
    show_code("src/train.py", "# Save the model only when", "torch.save(model.state_dict()")


# ---------- Questions ----------

def show_questions():

    params = read_json(PARAMS_PATH)
    hidden = params["hidden_size"]
    trials = pd.read_csv(TRIALS_PATH)
    best = trials.loc[trials["value"].idxmin()]
    predictions = pd.read_csv(PREDICTIONS_PATH)
    comparison = pd.read_csv(COMPARISON_PATH).set_index("Model")

    mae, rmse, r2 = evaluate_model(predictions["Actual"], predictions["Predicted"])

    bike_df = load_dataset()
    inputs = bike_df.shape[1] - 1
    weights = (inputs * hidden + hidden) + (hidden + 1)
    train_rows = int(len(bike_df) * TRAIN_PART)
    batches = -(-train_rows // BATCH_SIZE)

    # The best epoch was printed by train.py and written in README.md
    best_epoch = find("README.md", r"lowest at epoch (\d+)")
    best_loss = find("README.md", r"lowest at epoch \d+ \(([\d.]+)\)")
    last_loss = find("README.md", r"rose to ([\d.]+) by")
    epochs = find("src/train.py", r"EPOCHS = (\d+)")

    # Where the model is weak, worked out from the saved test predictions
    busy = predictions[predictions["Actual"] >= 500]
    busy_miss = (busy["Actual"] - busy["Predicted"]).abs().mean()
    too_low = (busy["Predicted"] < busy["Actual"]).mean()
    negative = (predictions["Predicted"] < 0).sum()

    forest = comparison.loc["Random Forest"]
    tuned = comparison.loc["Optuna Tuned PyTorch"]

    groups = {
        "Data and model": [
            ("Trace one batch through the model. What is the shape after each layer?",
             f"`[{BATCH_SIZE}, {inputs}]` goes in. After Linear: `[{BATCH_SIZE}, {hidden}]`. After ReLU: "
             f"`[{BATCH_SIZE}, {hidden}]`. After the last Linear: `[{BATCH_SIZE}, 1]`. "
             f"The model has {weights} weights and biases."),
            ("What is the difference between Dataset and DataLoader?",
             f"Dataset gives one record. DataLoader joins records into batches of {BATCH_SIZE}, "
             f"so one epoch has {batches} batches."),
            ("Why split by time and not randomly?",
             "The model must predict the future from the past. A random split would let it see later hours."),
            ("Why MSELoss?",
             "The model predicts a number, not a class. MSELoss also punishes big mistakes more."),
            ("Why were casual and registered removed?",
             "They add up to `cnt`, which is the answer. Keeping them would give the answer to the model."),
            ("Why is the scaler fitted on training data only?",
             "So no information about validation or test data leaks into training."),
            ("Why ReLU?",
             "Without it, two Linear layers together are the same as one straight line."),
        ],
        "Training loop": [
            ("Why call optimizer.zero_grad()? What if you forget it?",
             "PyTorch adds new gradients to the old ones. If you forget it, the updates become wrong. "
             "The table in the Training loop tab shows the gradients growing."),
            ("What do backward() and step() do?",
             "`backward()` works out how much each weight caused the error. `step()` changes the weights."),
            ("What does model.eval() change, and why torch.no_grad()?",
             "`eval()` switches layers like Dropout to test mode. BikeWise has none, but it is the correct habit. "
             "`no_grad()` skips gradients, which saves memory and time."),
        ],
        "Tuning": [
            ("Which hyperparameters did you tune, over what range, and how many runs?",
             f"`hidden_size` and `learning_rate`, in {len(trials)} trials. The ranges are in the Tuning tab. "
             f"Best values: {hidden} and {params['learning_rate']:.5f}."),
            ("Why a log scale for the learning rate?",
             "Small and large values then get an equal chance of being tried."),
            ("Did you use the test data for tuning?",
             "No. Trials are compared by validation RMSE only."),
            ("The best hidden size is the largest one in the range. What does that mean?",
             "A bigger model might be even better. The next step would be a wider range."),
        ],
        "MLflow": [
            ("Which is your best run, and why?",
             f"trial-{int(best['number'])}, because its validation RMSE is the lowest: {best['value']:.2f}."),
            ("What artifacts did you log, and where are they?",
             "The loss graph, both scalers and the model. They are in the `final-model` run on Databricks MLflow, "
             f"run ID `{read_json(MLFLOW_PATH)['run_id']}`."),
            ("How do you load the logged model and predict?",
             "Run `python -m src.predict`. It reads the model URI and calls `mlflow.pytorch.load_model`."),
        ],
        "Results": [
            ("What is your test result, and what does it mean?",
             f"MAE {mae:.2f}, RMSE {rmse:.2f}, R² {r2:.4f}. On average the model misses by {mae:.0f} bikes, "
             f"and it explains about {r2:.0%} of the changes in demand."),
            ("Where does overfitting start, and what did you do?",
             f"After epoch {best_epoch}. Validation loss was {best_loss} there and {last_loss} at epoch {epochs}. "
             f"The model from epoch {best_epoch} is the one that is saved."),
            ("Is this the best model?",
             f"No. On validation data Random Forest has RMSE {forest['RMSE']:.2f} and BikeWise has "
             f"{tuned['RMSE']:.2f}. The project asks for PyTorch, and Random Forest is often strong on table data."),
            ("What are the limitations?",
             f"It guesses too low in busy hours: when 500 or more bikes were rented, it was too low "
             f"{too_low:.0%} of the time and missed by {busy_miss:.0f} on average. {negative} test predictions "
             "were below zero, so the dashboard shows 0. The data covers one city, 2011 to 2012."),
        ],
    }

    for group, questions in groups.items():
        st.subheader(group)
        for question, answer in questions:
            with st.expander(question):
                st.markdown(answer)


def show_viva_page():

    tabs = st.tabs([
        "1. Data and model", "2. Training loop", "3. Tuning",
        "4. MLflow", "5. Results", "Class questions", "What, why, why not", "Questions"
    ])
    pages = [
        show_data_tab, show_loop_tab, show_tuning,
        show_mlflow, show_results, show_class_questions, show_choices, show_questions
    ]

    for tab, page in zip(tabs, pages):
        with tab:
            page()
