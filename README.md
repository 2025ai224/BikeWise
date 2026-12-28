# BikeWise - Bike Demand Predictor

BikeWise predicts how many bikes will be rented in one hour, using the weather and the time.
A PyTorch neural network is trained on the data, Optuna finds good hyperparameters, and MLflow (on Databricks) keeps every run and the final model.

**Live app:** https://bikewise-demand.streamlit.app/
## Group Members

| Name | Roll number |
|---|---|
| Abdullah Abuzar | 2025-AI-224 |
| Muhammad Abdullah | 2025-AI-210 |
| Muhammed Hamza | 2025-AI-231 |
| Talha Irshad | 2025-AI-229 |
## Dataset

UCI Bike Sharing Dataset, hourly file `hour.csv`.

- 17,379 records, 12 input features
- Target: `cnt` (total rentals in one hour)
- `casual` and `registered` are removed because they add up to `cnt`
- Split by time: 70% training (12,165), 15% validation (2,607), 15% test (2,607)
- Scalers are fitted on the training data only

## Model

| Layer | Output shape for one batch |
|---|---|
| Input | [64, 12] |
| Linear(12, 64) | [64, 64] |
| ReLU | [64, 64] |
| Linear(64, 1) | [64, 1] |

- Loss: `MSELoss`, because the model predicts a number
- Optimizer: Adam
- Batch size: 64
- Weights and biases: 897 (12 x 64 + 64 in the first layer, 64 + 1 in the second)

## Hyperparameter Tuning

Optuna ran 20 trials and compared them by validation RMSE.

| Hyperparameter | Range | Best value |
|---|---|---|
| `hidden_size` | 16 to 64, step 16 | 64 |
| `learning_rate` | 0.0001 to 0.01, log scale | 0.00869 |

Best trial: `trial-11`, validation RMSE 89.99.

## Results

Validation data:

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (average) | 194.14 | 253.97 | -0.29 |
| Linear Regression | 155.34 | 189.74 | 0.28 |
| Random Forest | 48.50 | 75.69 | 0.89 |
| Untuned PyTorch | 101.82 | 139.12 | 0.61 |
| Final tuned PyTorch | 61.35 | 86.65 | 0.85 |

Final PyTorch model on the test data: **MAE 65.10, RMSE 90.92, R2 0.82**.

Random Forest is still a little better than the neural network on this data.

**Overfitting:** the final training ran for 100 epochs. Validation loss was lowest at epoch 31 (0.3226) and rose to 0.5668 by epoch 100, while training loss stayed low. The model from epoch 31 is the one that is saved.

## Setup

Python 3.12, Windows:

```
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and write your Databricks host and token in it. Never commit `.env`.
The experiment path is `EXPERIMENT_NAME` in `src/tune.py` and `src/train.py`. Change it if you use another Databricks account.

## How to Run

Run from the project folder, in this order:

| Command | What it does |
|---|---|
| `python -m src.main` | Downloads, validates, transforms and saves the data |
| `python -m src.tune` | Runs 20 Optuna trials (optional, best values are already saved) |
| `python -m src.train` | Trains the final model and logs it in MLflow |
| `python -m src.test_evaluation` | Checks the saved model on the test data |
| `python -m src.predict` | Loads the model from MLflow and makes one prediction |
| `python -m src.compare_models` | Compares all models |
| `streamlit run app.py` | Opens the dashboard |

## What is Logged in MLflow

- Each trial: hyperparameters and validation RMSE
- `final-model` run: parameters, loss of every epoch, validation and test metrics, loss graph, both scalers and the model

## Files

| File | Purpose |
|---|---|
| `src/extract.py` | Downloads the dataset |
| `src/validate.py` | Checks columns, missing values and duplicates |
| `src/transform.py` | Removes columns that are not needed |
| `src/load.py` | Saves the processed data |
| `src/main.py` | Runs the data steps above |
| `src/data_loader.py` | Splits, scaling, Dataset and DataLoader |
| `src/model.py` | The neural network |
| `src/tune.py` | Optuna tuning |
| `src/train.py` | Final training and MLflow logging |
| `src/evaluate.py` | MAE, RMSE and R2 |
| `src/test_evaluation.py` | Test data results |
| `src/predict.py` | Prediction with the MLflow model |
| `src/compare_models.py` | Comparison with other models |
| `src/scene.py` | Draws the street picture for the dashboard |
| `src/cockpit.py` | Draws the handlebar and the round instruments for the dashboard |
| `src/predict_page.py` | Bike Demand page of the dashboard |
| `src/performance_page.py` | Model Performance page of the dashboard |
| `src/viva_choices.py` | What we used, why, and why not another option |
| `src/viva_page.py` | Viva page: code and live demos |
| `src/viva_class.py` | Class questions for the viva page |
| `app.py` | Streamlit dashboard |
