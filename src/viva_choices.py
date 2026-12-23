import json
from pathlib import Path
from textwrap import dedent

import streamlit as st


PROJECT_FOLDER = Path(__file__).resolve().parent.parent

# One entry for each choice made in the code.
# "code" is text from the file, used to find and show the real line.
CHOICES = [
    {
        "part": "1. Data and model",
        "used": "our own Dataset class",
        "other": "a ready-made dataset",
        "file": "src/data_loader.py",
        "code": "class BikeDataset(Dataset)",
        "lines": 9,
        "what": "`BikeDataset` turns our table into tensors and gives one record at a time.",
        "why": "Our data is a CSV file, and DataLoader needs to know its length and how to get one record.",
        "option": "A ready-made dataset, like the digit images in the lecture.",
        "why_not": "Ready-made datasets do not include our bike data.",
        "slide": "Deep Learning with PyTorch, slide 72 for DataLoader",
    },
    {
        "part": "1. Data and model",
        "used": "batches of 64",
        "other": "all rows at once",
        "file": "src/data_loader.py",
        "code": "train_loader = DataLoader(",
        "lines": 5,
        "what": "`DataLoader` gives batches of 64 records.",
        "why": "The weights are updated many times in one epoch, so the model learns faster.",
        "option": "Training on all rows in one step.",
        "why_not": "That gives one update per epoch. Our first version did this and its test R² was only about 0.52.",
        "slide": "Deep Learning with PyTorch, slide 72",
    },
    {
        "part": "1. Data and model",
        "used": "shuffle=True for training only",
        "other": "shuffling every split",
        "file": "src/data_loader.py",
        "code": "# Shuffle only the training data",
        "lines": 6,
        "what": "Only the training loader is shuffled.",
        "why": "A new order each epoch stops the model from learning the order of the rows.",
        "option": "Shuffling validation and test too.",
        "why_not": "It would not change their score, and a fixed order is easier to check.",
        "slide": "Deep Learning with PyTorch, slide 72",
    },
    {
        "part": "1. Data and model",
        "used": "StandardScaler",
        "other": "MinMaxScaler",
        "file": "src/data_loader.py",
        "code": "X_scaler = StandardScaler()",
        "lines": 4,
        "what": "`StandardScaler` gives each input mean 0 and standard deviation 1.",
        "why": "It is a good default, and inputs like hour and humidity get a similar size.",
        "option": "`MinMaxScaler`, which moves values into 0 to 1.",
        "why_not": "One very large value squeezes all the others near 0. We do not need a fixed 0 to 1 range.",
        "slide": "Machine Learning with scikit-learn, slides 25 and 26",
    },
    {
        "part": "1. Data and model",
        "used": "fit on training data only",
        "other": "fit on all data",
        "file": "src/data_loader.py",
        "code": "X_val = pd.DataFrame(",
        "lines": 2,
        "what": "The scaler is fitted on training data. Validation and test only use `transform`.",
        "why": "The model must not learn anything from data it will be tested on.",
        "option": "`fit_transform` on all rows, before the split.",
        "why_not": "The mean would include test data. That is data leakage, and the score would look too good.",
        "slide": "Machine Learning with scikit-learn, slide 32",
    },
    {
        "part": "1. Data and model",
        "used": "a split by time",
        "other": "train_test_split",
        "file": "src/data_loader.py",
        "code": "# Split data by time",
        "lines": 3,
        "what": "First 70% training, next 15% validation, last 15% test.",
        "why": "In real use the model predicts later hours from earlier ones.",
        "option": "`train_test_split`, which shuffles the rows.",
        "why_not": "Hours close to each other are similar. A random split would put near copies in both parts and give a score that is too good.",
        "slide": "Machine Learning with scikit-learn, slide 36",
    },
    {
        "part": "1. Data and model",
        "used": "one validation part",
        "other": "cross-validation",
        "file": "src/data_loader.py",
        "code": "validation_end = int(",
        "lines": 1,
        "what": "One fixed validation part is used for tuning and for choosing the epoch.",
        "why": "It is simple, and it keeps the time order.",
        "option": "5-fold cross-validation.",
        "why_not": "Every trial would need 5 trainings. Normal folds would also use later hours to predict earlier ones.",
        "slide": "Machine Learning with scikit-learn, slides 60 and 61",
    },
    {
        "part": "1. Data and model",
        "used": "an nn.Module class",
        "other": "nn.Sequential alone",
        "file": "src/model.py",
        "code": "class BikeDemandModel(nn.Module)",
        "lines": 13,
        "what": "A class based on `nn.Module`, with `nn.Sequential` inside it.",
        "why": "`hidden_size` can be changed, and tuning, training and prediction all use the same class.",
        "option": "Writing `nn.Sequential` again in every file.",
        "why_not": "The layers would be repeated, and one file could differ from another.",
        "slide": "Deep Learning with PyTorch, slides 60 and 61",
    },
    {
        "part": "1. Data and model",
        "used": "ReLU",
        "other": "sigmoid",
        "file": "src/model.py",
        "code": "nn.ReLU()",
        "lines": 1,
        "what": "`ReLU` sits between the two Linear layers.",
        "why": "It is simple and fast, the usual choice for hidden layers. Without an activation the layers become one straight line.",
        "option": "`sigmoid`.",
        "why_not": "It squeezes values between 0 and 1, and its gradients become very small, so learning is slower.",
        "slide": "Deep Learning with PyTorch, slide 57",
    },
    {
        "part": "1. Data and model",
        "used": "MSELoss",
        "other": "CrossEntropyLoss",
        "file": "src/train.py",
        "code": "loss_function = nn.MSELoss()",
        "lines": 1,
        "what": "`nn.MSELoss`, the average of the squared mistakes.",
        "why": "We predict a number of bikes. Big mistakes are punished more.",
        "option": "`nn.CrossEntropyLoss`.",
        "why_not": "It is for classes, for example which digit is in a picture. Our answer is not a class.",
        "slide": "Deep Learning with PyTorch, slide 62",
    },
    {
        "part": "1. Data and model",
        "used": "one hidden layer",
        "other": "many layers",
        "file": "src/model.py",
        "code": "nn.Linear(input_size, hidden_size)",
        "lines": 3,
        "what": "One hidden layer, with its size chosen by Optuna.",
        "why": "There are only 12 inputs, and a small model is easy to explain and quick to train.",
        "option": "A deeper network.",
        "why_not": "It has more weights and can overfit more easily. We did not test it, so it could be a next step.",
        "slide": "",
    },
    {
        "part": "2. Training loop",
        "used": "Adam",
        "other": "SGD",
        "file": "src/train.py",
        "code": "optimizer = torch.optim.Adam(",
        "lines": 4,
        "what": "The `Adam` optimizer.",
        "why": "It adapts the step size for each weight and is a good default.",
        "option": "`SGD`, the plain rule `w = w - lr * grad`.",
        "why_not": "It uses the same step size for all weights and usually needs more care with the learning rate.",
        "slide": "Deep Learning with PyTorch, slide 63",
    },
    {
        "part": "2. Training loop",
        "used": "zero_grad() in every batch",
        "other": "no zero_grad()",
        "file": "src/train.py",
        "code": "optimizer.zero_grad()",
        "lines": 3,
        "what": "`zero_grad()` is called before `backward()` in every batch.",
        "why": "PyTorch adds new gradients to the old ones.",
        "option": "Leaving it out.",
        "why_not": "Old gradients would mix with new ones and the updates would be wrong. The Training loop tab shows this.",
        "slide": "",
    },
    {
        "part": "2. Training loop",
        "used": "eval() and no_grad()",
        "other": "validating in training mode",
        "file": "src/train.py",
        "code": "def validate(",
        "lines": 10,
        "what": "Validation runs with `model.eval()` and inside `torch.no_grad()`.",
        "why": "`eval()` sets layers like Dropout to test mode. `no_grad()` is faster and uses less memory.",
        "option": "Validating without them.",
        "why_not": "It would waste memory. With Dropout or BatchNorm the score would also be wrong.",
        "slide": "Deep Learning with PyTorch, slide 76",
    },
    {
        "part": "2. Training loop",
        "used": "the best epoch",
        "other": "the last epoch",
        "file": "src/train.py",
        "code": "# Save the model only when",
        "lines": 5,
        "what": "The model is saved only when validation loss improves.",
        "why": "Later epochs overfit, so the last model is not the best one.",
        "option": "Saving the model after the last epoch.",
        "why_not": "Its validation loss was clearly higher than at the best epoch.",
        "slide": "Deep Learning with PyTorch, slide 79",
    },
    {
        "part": "2. Training loop",
        "used": "state_dict()",
        "other": "the whole model object",
        "file": "src/train.py",
        "code": "torch.save(model.state_dict()",
        "lines": 1,
        "what": "Only the weights are saved, with `state_dict()`.",
        "why": "It is a simple dictionary, and the class in `model.py` builds the network again.",
        "option": "`torch.save(model)`.",
        "why_not": "It ties the file to the exact code and folders, so it can break when they change.",
        "slide": "Deep Learning with PyTorch, slide 79",
    },
    {
        "part": "2. Training loop",
        "used": "manual_seed(42)",
        "other": "a random start",
        "file": "src/train.py",
        "code": "torch.manual_seed(42)",
        "lines": 1,
        "what": "The random seed is fixed.",
        "why": "A new run starts with the same weights and order, so results can be repeated closely.",
        "option": "No seed.",
        "why_not": "Every run would give a different score, and we could not tell what caused a change.",
        "slide": "",
    },
    {
        "part": "2. Training loop",
        "used": "100 epochs with a saved best",
        "other": "stopping early",
        "file": "src/train.py",
        "code": "EPOCHS = 100",
        "lines": 1,
        "what": "All 100 epochs run, and the best one is kept.",
        "why": "The graph then shows clearly where overfitting starts.",
        "option": "Stopping when validation loss stops improving.",
        "why_not": "It would save time, but the graph would end before overfitting is visible.",
        "slide": "",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "Optuna",
        "other": "GridSearchCV",
        "file": "src/tune.py",
        "code": "study = optuna.create_study(",
        "lines": 4,
        "what": "Optuna searches for the best hyperparameters.",
        "why": "It learns from past trials, takes any number in a range, and we set the number of runs.",
        "option": "`GridSearchCV`.",
        "why_not": "It tries every combination of values we type, also bad ones. It is also made for scikit-learn models, not for a PyTorch loop.",
        "slide": "Optuna and MLflow, slides 6 to 8",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "TPESampler",
        "other": "RandomSampler",
        "file": "src/tune.py",
        "code": "optuna.samplers.TPESampler",
        "lines": 1,
        "what": "`TPESampler`, Optuna's default.",
        "why": "After about 10 random trials it picks values near the good ones.",
        "option": "`RandomSampler`.",
        "why_not": "It never learns from earlier trials, so more of them are wasted.",
        "slide": "Optuna and MLflow, slide 14",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "log=True",
        "other": "a normal scale",
        "file": "src/tune.py",
        "code": "learning_rate = trial.suggest_float(",
        "lines": 3,
        "what": "The learning rate is picked on a log scale.",
        "why": "0.0001 to 0.001 gets as much attention as 0.001 to 0.01.",
        "option": "A normal, linear scale.",
        "why_not": "About 90% of the picks would be above 0.001, so small values would hardly be tried.",
        "slide": "Optuna and MLflow, slides 8 and 11",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "suggest_int with step=16",
        "other": "suggest_categorical",
        "file": "src/tune.py",
        "code": "hidden_size = trial.suggest_int(",
        "lines": 3,
        "what": "`suggest_int(16, 64, step=16)` gives 16, 32, 48 or 64.",
        "why": "The size is a number with an order, and Optuna can use that order.",
        "option": "`suggest_categorical([16, 32, 48, 64])`.",
        "why_not": "It treats sizes as names without an order. It is meant for choices like a criterion.",
        "slide": "Optuna and MLflow, slide 11",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "these two ranges",
        "other": "wider ranges",
        "file": "src/tune.py",
        "code": "\"hidden_size\", 16, 64, step=16",
        "lines": 1,
        "what": "16 to 64 neurons, and a learning rate from 0.0001 to 0.01.",
        "why": "There are only 12 inputs, so small sizes are enough to start. 0.001 is Adam's default, and we go ten times lower and higher.",
        "option": "Much wider ranges.",
        "why_not": "They need more trials. But the best size was 64, the edge of the range, so going higher is the next step.",
        "slide": "",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "20 trials",
        "other": "many more trials",
        "file": "src/tune.py",
        "code": "n_trials=20",
        "lines": 1,
        "what": "20 trials.",
        "why": "The best trials were already close to each other, and the search takes about 10 minutes.",
        "option": "100 or more trials.",
        "why_not": "It would take much longer for only two hyperparameters.",
        "slide": "Optuna and MLflow, slide 13",
    },
    {
        "part": "3. Hyperparameter tuning",
        "used": "validation RMSE as the goal",
        "other": "test RMSE",
        "file": "src/tune.py",
        "code": "# Test data is not used during tuning",
        "lines": 2,
        "what": "Trials are compared by validation RMSE.",
        "why": "The test data stays unseen, so the final score is honest.",
        "option": "Choosing by test RMSE.",
        "why_not": "We would pick the settings that suit the test data, and the score would no longer be fair.",
        "slide": "Optuna and MLflow, slide 15",
    },
    {
        "part": "4. MLflow tracking",
        "used": "MLflow",
        "other": "a Python list",
        "file": "src/tune.py",
        "code": "with mlflow.start_run(",
        "lines": 4,
        "what": "Every trial and the final model are MLflow runs.",
        "why": "Parameters, metrics and files stay saved and can be compared later.",
        "option": "Keeping results in a list or on paper.",
        "why_not": "A list is gone after a restart, and a teammate cannot see it.",
        "slide": "Optuna and MLflow, slide 16",
    },
    {
        "part": "4. MLflow tracking",
        "used": "Databricks",
        "other": "mlflow ui on the laptop",
        "file": "src/train.py",
        "code": "mlflow.set_tracking_uri(\"databricks\")",
        "lines": 1,
        "what": "The tracking server is on Databricks.",
        "why": "Runs are in the cloud, so they open from any laptop after signing in.",
        "option": "`mlflow ui`, which runs on one laptop.",
        "why_not": "It also works, but the runs would stay on that laptop only. The weak point of Databricks is that it needs internet.",
        "slide": "Optuna and MLflow, slides 19 and 21",
    },
    {
        "part": "4. MLflow tracking",
        "used": "a token in .env",
        "other": "a token in the code",
        "file": "src/train.py",
        "code": "load_dotenv(project_folder / \".env\")",
        "lines": 1,
        "what": "The Databricks host and token are read from `.env`.",
        "why": "The repo is public, and `.env` is in `.gitignore`.",
        "option": "Writing the token in the code with `os.environ`, as in the short lecture example.",
        "why_not": "Anyone could use our account from GitHub.",
        "slide": "Optuna and MLflow, slide 22",
    },
    {
        "part": "4. MLflow tracking",
        "used": "loss for every epoch",
        "other": "only the final loss",
        "file": "src/train.py",
        "code": "mlflow.log_metrics(",
        "lines": 7,
        "what": "Training and validation loss are logged with `step` for every epoch.",
        "why": "MLflow can draw the curves, and overfitting is visible.",
        "option": "Logging one number at the end.",
        "why_not": "We would know the result but not where overfitting started.",
        "slide": "Optuna and MLflow, slide 23",
    },
    {
        "part": "4. MLflow tracking",
        "used": "log_model",
        "other": "only the .pth file",
        "file": "src/train.py",
        "code": "model_info = mlflow.pytorch.log_model(",
        "lines": 5,
        "what": "`mlflow.pytorch.log_model` saves the model inside the run.",
        "why": "The model stays with its own parameters and metrics, and loads from one address.",
        "option": "Only the `.pth` file on the laptop.",
        "why_not": "The file does not say which run or settings made it.",
        "slide": "",
    },
    {
        "part": "5. Results",
        "used": "RMSE",
        "other": "MAE or R²",
        "file": "src/evaluate.py",
        "code": "rmse = np.sqrt(",
        "lines": 1,
        "what": "RMSE is the main number. MAE and R² are shown too.",
        "why": "It is in bikes, and it punishes big mistakes, which matter in busy hours.",
        "option": "MAE or R² alone.",
        "why_not": "MAE treats all mistakes the same way. R² has no unit, so it does not say how many bikes we miss.",
        "slide": "Machine Learning with scikit-learn, slide 53",
    },
    {
        "part": "5. Results",
        "used": "a test at the end",
        "other": "checking the test score often",
        "file": "src/test_evaluation.py",
        "code": "# Load test data",
        "lines": 6,
        "what": "The test data is used only for the final model.",
        "why": "It shows how the model does on hours it never saw.",
        "option": "Looking at the test score after every change.",
        "why_not": "We would slowly fit our choices to the test data.",
        "slide": "Optuna and MLflow, slide 15",
    },
    {
        "part": "5. Results",
        "used": "a comparison with other models",
        "other": "only our own score",
        "file": "src/compare_models.py",
        "code": "RandomForestRegressor(",
        "lines": 4,
        "what": "The model is compared with an average, Linear Regression and Random Forest.",
        "why": "A score means little alone. The comparison shows that the network learned something useful.",
        "option": "Reporting only our own RMSE.",
        "why_not": "Nobody could tell if it is good. It also shows honestly that Random Forest is a little better.",
        "slide": "Machine Learning with scikit-learn, slide 70",
    },
    {
        "part": "5. Results",
        "used": "PyTorch",
        "other": "Random Forest",
        "file": "src/model.py",
        "code": "import torch.nn as nn",
        "lines": 1,
        "what": "The final model is a PyTorch network.",
        "why": "The project asks for a PyTorch model that we train ourselves.",
        "option": "Random Forest, which has a lower RMSE here.",
        "why_not": "It would not show a training loop, loss curves or epochs, which this project is about. For real use, Random Forest would be a fair choice.",
        "slide": "Machine Learning with scikit-learn, slide 44",
    },
]


def get_code(file_name, text, count):
    """Return the first line number and a few lines of a project file, starting at text."""

    content = (PROJECT_FOLDER / file_name).read_text(encoding="utf-8")

    # A notebook is JSON, so join the code of its cells first
    if file_name.endswith(".ipynb"):
        cells = json.loads(content)["cells"]
        content = "\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
        )

    lines = content.splitlines()
    start = next(i for i, line in enumerate(lines) if text in line)

    return start + 1, dedent("\n".join(lines[start:start + count]))


def show_choices():

    parts = list(dict.fromkeys(choice["part"] for choice in CHOICES))

    left, right = st.columns([2, 1], vertical_alignment="bottom")
    part = left.selectbox("Rubric part", parts)
    practice = right.toggle("Practice mode: hide the answers")

    st.write("What did you use, why, and why not the other option?")

    for choice in CHOICES:

        if choice["part"] != part:
            continue

        with st.expander(f"{choice['used']}, not {choice['other']}"):

            line, code = get_code(choice["file"], choice["code"], choice["lines"])
            place = choice["file"]

            if not place.endswith(".ipynb"):
                place += f", line {line}"

            st.caption(place)
            st.code(code, language="python", wrap_lines=True)

            if practice:
                st.write("Explain it in your own words, then turn practice mode off.")
                continue

            st.markdown(f"**What we used:** {choice['what']}")
            st.markdown(f"**Why:** {choice['why']}")
            st.markdown(f"**Other option:** {choice['option']}")
            st.markdown(f"**Why not:** {choice['why_not']}")

            if choice["slide"]:
                st.caption(f"Lecture slides: {choice['slide']}")
