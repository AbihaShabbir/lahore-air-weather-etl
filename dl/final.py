"""STEP 3b: train the FINAL MLP with the best Optuna settings, score the TEST set once,
compare with the baseline and Project 2, and register the model in MLflow.

    D:\\pfai-venv\\Scripts\\python.exe -m dl.final       (needs outputs/dl/tuning.json from dl/tune.py)

The final model trains on the WHOLE training part for a FIXED number of epochs (the median best
epoch of the best trial's folds), because there is no validation set left for early stopping.
The test set is used exactly once, at the end.
"""
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import sklearn
import torch
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from ml import ml_config as mc

from . import data_torch, plots, train_loop
from . import dl_config as dc
from .model import MLP


def scores(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(4)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": [{"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                       "support": int(s[i])} for i, c in enumerate(mc.CLASS_NAMES)],
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(4))).tolist(),
    }


def project2_best() -> dict:
    p2 = json.loads(mc.METRICS_PATH.read_text(encoding="utf-8"))
    best = next(m for m in p2["models"] if m["name"] == p2["best"])
    return {"name": best["name"], "test": best["test"], "cv_macro_f1": best["cv_macro_f1"],
            "cv_std": best["cv_std"], "test_period": f"{p2['data']['test_start']} to {p2['data']['test_end']}"}


def metric_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def run() -> dict:
    t0 = time.time()
    if not dc.TUNING_PATH.exists():
        raise FileNotFoundError("outputs/dl/tuning.json not found - run  python -m dl.tune  first")
    tune = json.loads(dc.TUNING_PATH.read_text(encoding="utf-8"))
    bp = tune["best_params"]
    hidden_sizes = [bp["hidden_size"]] * bp["n_layers"]
    epochs = max(dc.MIN_FINAL_EPOCHS, int(tune["best_median_epoch"]))

    # ---- train on the FULL training part (no test data involved) ----------------------------
    train_df, test_df = data_torch.frames()
    pre, X_train, y_train = data_torch.fit_transform(train_df)
    print(f"Final training: {len(train_df):,} rows ({train_df['time'].min():%d %b %Y} to "
          f"{train_df['time'].max():%d %b %Y}), {epochs} epochs, layers {hidden_sizes}, "
          f"dropout {bp['dropout']:.2f}, lr {bp['lr']:.1e}, weight decay {bp['weight_decay']:.1e}, "
          f"batch {bp['batch_size']}")

    mlflow.set_tracking_uri(dc.MLFLOW_URI)
    mlflow.set_experiment(dc.EXPERIMENT)
    with mlflow.start_run(run_name="final") as run:
        mlflow.log_params({**bp, "hidden_sizes": str(hidden_sizes), "epochs": epochs, "seed": dc.SEED,
                           "optimizer": "AdamW", "loss": "CrossEntropyLoss (class-weighted)",
                           "train_rows": len(train_df), "test_rows": len(test_df),
                           "n_features": X_train.shape[1], "tuning_run": tune["mlflow_parent_run"]})
        mlflow.log_metrics({"cv_macro_f1_mean": tune["best_cv_macro_f1"], "cv_macro_f1_std": tune["best_cv_std"]})

        train_loop.seed_everything(dc.SEED)
        model = MLP(X_train.shape[1], hidden_sizes, bp["dropout"])
        losses = train_loop.fit_fixed(model, data_torch.make_loader(X_train, y_train, bp["batch_size"], True),
                                      y_train, bp["lr"], bp["weight_decay"], epochs)

        # ---- the ONE look at the test set ------------------------------------------------------
        X_test, y_test = data_torch.transform(pre, test_df)
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(X_test)).argmax(dim=1).numpy()
        mlp = scores(y_test, pred)

        dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        base = scores(y_test, dummy.predict(X_test))
        p2 = project2_best()

        rows = [
            {"model": "Baseline (most frequent class)", "source": "this script, same test set"},
            {"model": f"Project 2 best: {p2['name']}", "source": "outputs/ml/metrics.json"},
            {"model": "Project 3: PyTorch MLP", "source": "this script"},
        ]
        for row, s in zip(rows, (base, p2["test"], mlp)):
            row.update({"test_accuracy": round(s["accuracy"], 4), "test_macro_f1": round(s["macro_f1"], 4),
                        "test_balanced_accuracy": round(s["balanced_accuracy"], 4)})
        comp = pd.DataFrame(rows)[["model", "test_accuracy", "test_macro_f1", "test_balanced_accuracy", "source"]]

        # ---- save outputs/dl and log everything ------------------------------------------------
        dc.DL_OUT.mkdir(parents=True, exist_ok=True)
        comp.to_csv(dc.DL_OUT / "comparison.csv", index=False)
        charts = [plots.learning_curve(losses), plots.confusion(mlp["confusion"]), plots.comparison(rows)]
        res = {
            "generated": datetime.now().strftime("%d %b %Y"),
            "torch_version": torch.__version__, "mlflow_version": mlflow.__version__,
            "sklearn_version": sklearn.__version__,
            "data": {"train_rows": len(train_df), "test_rows": len(test_df),
                     "train_start": f"{train_df['time'].min():%d %b %Y}", "train_end": f"{train_df['time'].max():%d %b %Y}",
                     "test_start": f"{test_df['time'].min():%d %b %Y}", "test_end": f"{test_df['time'].max():%d %b %Y}",
                     "same_test_period_as_project2": p2["test_period"]},
            "tuning": {k: tune[k] for k in ("n_trials", "n_complete", "n_pruned", "best_trial", "best_params",
                                            "best_cv_macro_f1", "best_cv_std", "best_fold_f1s",
                                            "best_fold_epochs", "best_median_epoch", "seconds")},
            "final": {"hidden_sizes": hidden_sizes, "epochs": epochs, "train_loss": losses},
            "test": {"mlp": mlp, "baseline": base, "project2_best": p2},
            "comparison": comp.to_dict("records"),
            "mlflow": {"experiment": dc.EXPERIMENT, "final_run": run.info.run_id,
                       "registered_model": dc.REGISTERED_MODEL},
        }
        dc.METRICS_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        mlflow.log_metrics({"test_accuracy": mlp["accuracy"], "test_macro_f1": mlp["macro_f1"],
                            "test_balanced_accuracy": mlp["balanced_accuracy"],
                            "baseline_test_macro_f1": base["macro_f1"],
                            "project2_test_macro_f1": p2["test"]["macro_f1"]})
        for pc in mlp["per_class"]:
            n = metric_name(pc["class"])
            mlflow.log_metrics({f"test_precision_{n}": pc["precision"], f"test_recall_{n}": pc["recall"],
                                f"test_f1_{n}": pc["f1"]})
        for path in charts:
            mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(dc.DL_OUT / "comparison.csv"))
        mlflow.log_artifact(str(dc.METRICS_PATH))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preprocessor.joblib"
            joblib.dump(pre, path)
            mlflow.log_artifact(str(path), artifact_path="preprocessor")

        example = X_test[:5]
        with torch.no_grad():
            out = model(torch.from_numpy(example)).numpy()
        info = mlflow.pytorch.log_model(model, name="model", input_example=example,
                                        signature=infer_signature(example, out),
                                        serialization_format="pickle",
                                        registered_model_name=dc.REGISTERED_MODEL)

    secs = time.time() - t0
    print("\nTest set (used once):")
    print(comp[["model", "test_accuracy", "test_macro_f1", "test_balanced_accuracy"]].to_string(index=False))
    print("\nMLP per class (test):")
    for pc in mlp["per_class"]:
        print(f"  {pc['class']:<18} precision {pc['precision']:.2f}  recall {pc['recall']:.2f}  "
              f"F1 {pc['f1']:.2f}  ({pc['support']} hours)")
    print(f"\nRegistered model: {dc.REGISTERED_MODEL} version {info.registered_model_version}")
    print(f"Saved: {dc.DL_OUT}  |  final run {run.info.run_id}  |  {secs:.0f}s")
    res["seconds"] = secs
    return res


if __name__ == "__main__":
    run()
