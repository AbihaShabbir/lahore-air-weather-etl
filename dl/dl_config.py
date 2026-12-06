"""Settings for the deep-learning stage (Project 3). Change things here."""

SEED = 42

# ---- MLflow: where runs are recorded ------------------------------------------
MLFLOW_URI = "sqlite:///mlflow.db"          # a local database file in the project folder
EXPERIMENT = "lahore-pm25-severity"
REGISTERED_MODEL = "pm25-severity-mlp"

# ---- training length ----------------------------------------------------------
MAX_EPOCHS = 60       # upper limit on passes over the training data
PATIENCE = 8          # stop if validation macro F1 has not improved for this many epochs

# ---- default hyperparameters ----------------------------------------------------
# ---- Optuna tuning (dl/tune.py) -----------------------------------------------------
N_TRIALS = 25         # how many hyperparameter combinations Optuna tries
MIN_FINAL_EPOCHS = 5  # the final model trains for at least this many epochs

# ---- where results are saved ---------------------------------------------------------
import config  # noqa: E402  (the Project 1 settings: same project folder)

DL_OUT = config.OUTPUT_DIR / "dl"         # outputs/dl: charts, metrics.json, comparison.csv
TUNING_PATH = DL_OUT / "tuning.json"           # result of dl/tune.py, read by dl/final.py
METRICS_PATH = DL_OUT / "metrics.json"

DEFAULT_PARAMS = {
    "hidden_sizes": [128, 128],   # 2 hidden layers with 128 neurons each
    "dropout": 0.2,               # share of neurons switched off at random while training
    "lr": 1e-3,                   # learning rate of the AdamW optimizer
    "weight_decay": 1e-4,         # small penalty on large weights (regularisation)
    "batch_size": 128,            # rows per training step
}
