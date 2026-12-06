"""Train ONE MLP with the default hyperparameters and record everything in MLflow.

    D:\\pfai-venv\\Scripts\\python.exe -m dl.run_one
    mlflow ui --backend-store-uri sqlite:///mlflow.db        (then open http://127.0.0.1:5000)

Uses only the fit and validation sets. The test set is NOT touched in this step.
"""
import tempfile
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch
from mlflow.models import infer_signature

from . import data_torch, train_loop
from . import dl_config as dc
from .model import MLP


def learning_curve(history: dict, best_epoch: int):
    """Two panels: losses (left) and validation macro F1 (right), best epoch marked."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(epochs, history["train_loss"], color="#93b4f5", lw=2, label="Training loss")
    a.plot(epochs, history["val_loss"], color="#2563eb", lw=2, label="Validation loss")
    a.set_xlabel("Epoch"); a.set_ylabel("Weighted cross-entropy loss"); a.set_title("Loss", loc="left")
    b.plot(epochs, history["val_macro_f1"], color="#2563eb", lw=2)
    b.set_xlabel("Epoch"); b.set_ylabel("Macro F1"); b.set_title("Validation macro F1", loc="left")
    for ax in (a, b):
        ax.axvline(best_epoch, color="#c2410c", ls="--", lw=1.2, label=f"Best epoch ({best_epoch})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    a.legend(frameon=False); b.legend(frameon=False)
    fig.tight_layout()
    return fig


def main():
    t0 = time.time()
    p = dc.DEFAULT_PARAMS
    train_loop.seed_everything(dc.SEED)

    print("Loading data ...")
    d = data_torch.load()
    fit_loader, val_loader = data_torch.loaders(d, p["batch_size"])
    print(f"  fit {len(d.y_fit):,} rows ({d.fit_times[0]:%d %b %Y} to {d.fit_times[1]:%d %b %Y}) | "
          f"validation {len(d.y_val):,} rows ({d.val_times[0]:%d %b %Y} to {d.val_times[1]:%d %b %Y}) | "
          f"{d.n_features} features | test set not used")

    model = MLP(d.n_features, p["hidden_sizes"], p["dropout"])

    mlflow.set_tracking_uri(dc.MLFLOW_URI)
    mlflow.set_experiment(dc.EXPERIMENT)
    with mlflow.start_run(run_name="mlp-default") as run:
        mlflow.log_params({**{k: (str(v) if isinstance(v, list) else v) for k, v in p.items()},
                           "max_epochs": dc.MAX_EPOCHS, "patience": dc.PATIENCE, "seed": dc.SEED,
                           "optimizer": "AdamW", "loss": "CrossEntropyLoss (class-weighted)",
                           "n_features": d.n_features, "fit_rows": len(d.y_fit), "val_rows": len(d.y_val)})

        print("Training ...")
        res = train_loop.fit(model, fit_loader, val_loader, d.y_fit, p["lr"], p["weight_decay"])

        mlflow.log_metric("best_val_macro_f1", res["best_val_macro_f1"])
        mlflow.log_metric("best_epoch", res["best_epoch"])
        mlflow.log_metric("epochs_run", res["epochs_run"])
        mlflow.log_metric("train_seconds", time.time() - t0)

        fig = learning_curve(res["history"], res["best_epoch"])
        mlflow.log_figure(fig, "learning_curve.png")
        plt.close(fig)

        # The model expects PREPROCESSED inputs, so the fitted preprocessor is saved with the run.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preprocessor.joblib"
            joblib.dump(d.preprocessor, path)
            mlflow.log_artifact(str(path), artifact_path="preprocessor")

        model.eval()
        example = d.X_val[:5]
        with torch.no_grad():
            out = model(torch.from_numpy(example)).numpy()
        # "pickle" saves the normal PyTorch module, so load_model() gives back an MLP
        # (with .eval() etc.). MLflow 3's default ("pt2") would save a torch.export graph instead.
        mlflow.pytorch.log_model(model, name="model", input_example=example,
                                 signature=infer_signature(example, out),
                                 serialization_format="pickle")

    secs = time.time() - t0
    print(f"\nBest validation macro F1: {res['best_val_macro_f1']:.4f} at epoch {res['best_epoch']} "
          f"({res['epochs_run']} epochs run, early stopping patience {dc.PATIENCE})")
    print(f"MLflow run: {run.info.run_id}  (experiment '{dc.EXPERIMENT}')")
    print(f"Done in {secs:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"DL TRAINING FAILED: {e}")
        raise SystemExit(1)
