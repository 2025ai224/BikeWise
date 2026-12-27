# Team roles: BikeWise

We worked on this project together, and all four of us know every part. For the viva, each member is responsible for one main part and explains it first.

## Main work

| Member | Roll number | Main part | Files |
|---|---|---|---|
| Abdullah Abuzar | 2025-AI-224 | Compare and test: train the untuned network, compare 5 models, test score | `src/compare_models.py`, `src/evaluate.py`, `src/test_evaluation.py` |
| Muhammad Abdullah | 2025-AI-210 | Train: neural network, device, training loop, best epoch, MLflow `final-model` | `src/model.py`, `src/train.py` |
| Muhammed Hamza | 2025-AI-231 | Tune: Optuna with 20 trials, each trial saved in MLflow | `src/tune.py` |
| Talha Irshad | 2025-AI-229 | Prepare the data and predict: ETL, split by time, scaling, Dataset and DataLoader, load the model from MLflow | `src/extract.py`, `src/validate.py`, `src/transform.py`, `src/load.py`, `src/main.py`, `src/data_loader.py`, `src/predict.py` |

## Also explains

| Member | Topic |
|---|---|
| Abdullah Abuzar | Overfitting: why the best epoch is saved |
| Muhammad Abdullah | The 5 steps of the training loop |
| Muhammed Hamza | Search space, and why trial 11 is the best |
| Talha Irshad | Why the scaler is fitted on training data only |

## Dashboard and supporting files

| Member | Files |
|---|---|
| Abdullah Abuzar | `app.py`, `README.md` |
| Muhammad Abdullah | `public/style.css`, `src/scene.py` |
| Muhammed Hamza | `src/performance_page.py`, `src/viva_page.py`, `.streamlit/config.toml` |
| Talha Irshad | `src/predict_page.py`, `src/viva_choices.py`, `src/viva_class.py`, `requirements.txt` |
