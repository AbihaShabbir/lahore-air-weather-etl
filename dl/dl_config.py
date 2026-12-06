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
DEFAULT_PARAMS = {
    "hidden_sizes": [128, 128],   # 2 hidden layers with 128 neurons each
    "dropout": 0.2,               # share of neurons switched off at random while training
    "lr": 1e-3,                   # learning rate of the AdamW optimizer
    "weight_decay": 1e-4,         # small penalty on large weights (regularisation)
    "batch_size": 128,            # rows per training step
}
