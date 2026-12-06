"""STEP 3a: tune the MLP's hyperparameters with Optuna, using time-series cross-validation
on the TRAINING part only (the test set is never read here).

    D:\\pfai-venv\\Scripts\\python.exe -m dl.tune        (or run_dl.py, which also runs dl/final.py)

For every trial Optuna picks hyperparameters; we score them on 4 expanding-window folds
(TimeSeriesSplit, 24 h gap, same idea as Project 2). In each fold a NEW preprocessor is fitted
on that fold's training rows only, the MLP trains with early stopping on that fold's validation
rows, and we keep the fold's best validation macro F1. The trial's score is the mean over folds.
After each fold Optuna may PRUNE (stop) a trial that is clearly worse than the others.
"""
import json
import time

import mlflow
import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit

from ml import ml_config as mc

from . import data_torch, plots, train_loop
from . import dl_config as dc
from .model import MLP


def suggest(trial) -> dict:
    """The search space."""
    n_layers = trial.suggest_int("n_layers", 1, 3)
    hidden = trial.suggest_int("hidden_size", 16, 256, log=True)
    return {
        "n_layers": n_layers,
        "hidden_size": hidden,
        "hidden_sizes": [hidden] * n_layers,
        "dropout": trial.suggest_float("dropout", 0.0, 0.6),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
    }


def make_objective(train_df):
    folds = list(TimeSeriesSplit(n_splits=mc.CV_SPLITS, gap=mc.CV_GAP).split(train_df))

    def objective(trial):
        p = suggest(trial)
        t0 = time.time()
        f1s, epochs, pruned = [], [], False
        with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True):
            mlflow.log_params({k: (str(v) if isinstance(v, list) else v) for k, v in p.items()})
            for i, (tr_idx, va_idx) in enumerate(folds):
                # preprocessing learned from this fold's training rows only
                pre, X_tr, y_tr = data_torch.fit_transform(train_df.iloc[tr_idx])
                X_va, y_va = data_torch.transform(pre, train_df.iloc[va_idx])
                train_loop.seed_everything(dc.SEED)
                model = MLP(X_tr.shape[1], p["hidden_sizes"], p["dropout"])
                res = train_loop.fit(model,
                                     data_torch.make_loader(X_tr, y_tr, p["batch_size"], shuffle=True),
                                     data_torch.make_loader(X_va, y_va, p["batch_size"], shuffle=False),
                                     y_tr, p["lr"], p["weight_decay"], log_to_mlflow=False)
                f1s.append(res["best_val_macro_f1"])
                epochs.append(res["best_epoch"])
                mlflow.log_metric("fold_macro_f1", res["best_val_macro_f1"], step=i)
                mlflow.log_metric("fold_best_epoch", res["best_epoch"], step=i)

                trial.report(float(np.mean(f1s)), step=i)
                if trial.should_prune():
                    pruned = True
                    break

            mean, std = float(np.mean(f1s)), float(np.std(f1s))
            median_epoch = int(np.median(epochs))
            mlflow.log_metrics({"cv_macro_f1_mean": mean, "cv_macro_f1_std": std,
                                "median_best_epoch": median_epoch, "folds_done": len(f1s),
                                "trial_seconds": time.time() - t0})
            mlflow.set_tag("pruned", str(pruned).lower())
        for k, v in (("fold_f1s", f1s), ("fold_best_epochs", epochs), ("cv_std", std),
                     ("cv_mean_so_far", mean), ("median_best_epoch", median_epoch),
                     ("seconds", time.time() - t0)):
            trial.set_user_attr(k, v)
        if pruned:
            raise optuna.TrialPruned()
        return mean

    return objective


def run(n_trials: int = dc.N_TRIALS) -> dict:
    t0 = time.time()
    train_df, _ = data_torch.frames()          # the test part is thrown away here on purpose
    print(f"Tuning on the training part only: {len(train_df):,} rows, "
          f"{mc.CV_SPLITS} time-series folds (gap {mc.CV_GAP} h), {n_trials} trials")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name="mlp-pm25-severity", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=dc.SEED),
        # prune a trial if, after at least 2 folds, its running mean is below the median of
        # earlier trials at the same fold (only after 5 trials have finished)
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))

    def progress(study, t):
        state = "pruned" if t.state == optuna.trial.TrialState.PRUNED else "done"
        f1s = t.user_attrs.get("fold_f1s", [])
        print(f"  trial {t.number:2d} {state:<6} CV F1 {t.user_attrs.get('cv_mean_so_far', float('nan')):.3f} "
              f"({len(f1s)} folds, {t.user_attrs.get('seconds', 0):.0f}s) | layers {t.params['n_layers']} x "
              f"{t.params['hidden_size']}, dropout {t.params['dropout']:.2f}, lr {t.params['lr']:.1e}, "
              f"wd {t.params['weight_decay']:.1e}, batch {t.params['batch_size']}")

    mlflow.set_tracking_uri(dc.MLFLOW_URI)
    mlflow.set_experiment(dc.EXPERIMENT)
    with mlflow.start_run(run_name="optuna-study") as parent:
        mlflow.log_params({"n_trials": n_trials, "cv_splits": mc.CV_SPLITS, "cv_gap_hours": mc.CV_GAP,
                           "sampler": "TPE (seed 42)", "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=1)",
                           "max_epochs": dc.MAX_EPOCHS, "patience": dc.PATIENCE, "train_rows": len(train_df)})
        study.optimize(make_objective(train_df), n_trials=n_trials, callbacks=[progress])

        best = study.best_trial
        trials = [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
                   "cv_mean_so_far": t.user_attrs.get("cv_mean_so_far"), "cv_std": t.user_attrs.get("cv_std"),
                   "fold_f1s": t.user_attrs.get("fold_f1s"), "fold_best_epochs": t.user_attrs.get("fold_best_epochs"),
                   "seconds": t.user_attrs.get("seconds")} for t in study.trials]
        n_pruned = sum(t["state"] == "PRUNED" for t in trials)
        result = {
            "n_trials": len(trials), "n_complete": len(trials) - n_pruned, "n_pruned": n_pruned,
            "best_trial": best.number, "best_params": best.params,
            "best_cv_macro_f1": best.value, "best_cv_std": best.user_attrs["cv_std"],
            "best_fold_f1s": best.user_attrs["fold_f1s"],
            "best_fold_epochs": best.user_attrs["fold_best_epochs"],
            "best_median_epoch": best.user_attrs["median_best_epoch"],
            "cv": {"splits": mc.CV_SPLITS, "gap_hours": mc.CV_GAP},
            "seconds": round(time.time() - t0, 1), "mlflow_parent_run": parent.info.run_id,
            "trials": trials,
        }
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metrics({"best_cv_macro_f1": best.value, "best_cv_std": result["best_cv_std"],
                            "n_complete": result["n_complete"], "n_pruned": n_pruned,
                            "tuning_seconds": result["seconds"]})
        dc.DL_OUT.mkdir(parents=True, exist_ok=True)
        dc.TUNING_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(plots.trial_history(trials)))
        mlflow.log_artifact(str(dc.TUNING_PATH))

    print(f"Best trial {best.number}: CV macro F1 {best.value:.3f} ± {result['best_cv_std']:.3f} "
          f"(folds {', '.join(f'{f:.3f}' for f in result['best_fold_f1s'])}; best epochs {result['best_fold_epochs']})")
    print(f"{result['n_complete']} finished, {n_pruned} pruned, {result['seconds']:.0f}s")
    return result


if __name__ == "__main__":
    run()
