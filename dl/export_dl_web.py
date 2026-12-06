"""Turn the Project 3 results into web/dl_data.js for the website's deep-learning page (deep.html).

Reads outputs/dl/metrics.json and outputs/dl/tuning.json (written by dl/final.py and dl/tune.py),
plus the MLflow database for the run count and the registered model version.
The findings are written FROM the numbers with if/else, so they stay true when results change.
"""
import json
import sys

import config
from ml import ml_config as mc

from . import dl_config as dc

WEB_DATA_PATH = config.BASE / "web" / "dl_data.js"


def mlflow_info() -> dict:
    """Run count and registered model version from mlflow.db (if it is there)."""
    info = {"experiment": dc.EXPERIMENT, "registered_model": dc.REGISTERED_MODEL,
            "version": None, "n_runs": None,
            "ui_command": "mlflow ui --backend-store-uri sqlite:///mlflow.db"}
    try:
        import mlflow
        from mlflow import MlflowClient
        mlflow.set_tracking_uri(dc.MLFLOW_URI)
        c = MlflowClient()
        exp = c.get_experiment_by_name(dc.EXPERIMENT)
        if exp is not None:
            info["n_runs"] = len(c.search_runs([exp.experiment_id], max_results=10000))
        versions = c.search_model_versions(f"name='{dc.REGISTERED_MODEL}'")
        if versions:
            info["version"] = max(int(v.version) for v in versions)
    except Exception as e:                       # the page still works without MLflow details
        print(f"  (MLflow details not available: {e})")
    return info


def findings(mlp, p2, base, tune, data, months_unseen) -> list:
    out = []
    d = mlp["macro_f1"] - p2["macro_f1"]
    if abs(d) <= 0.02:
        out.append(f"On the test set the PyTorch MLP and the Project 2 model ({p2['name']}) score about the same "
                   f"macro F1 ({mlp['macro_f1']:.2f} vs {p2['macro_f1']:.2f}). Both are well above the baseline "
                   f"({base['macro_f1']:.2f})." if min(mlp["macro_f1"], p2["macro_f1"]) > base["macro_f1"] + 0.05 else
                   f"On the test set the PyTorch MLP and the Project 2 model ({p2['name']}) score about the same "
                   f"macro F1 ({mlp['macro_f1']:.2f} vs {p2['macro_f1']:.2f}); the baseline scores {base['macro_f1']:.2f}.")
    else:
        word = "lower" if d < 0 else "higher"
        out.append(f"The PyTorch MLP's test macro F1 ({mlp['macro_f1']:.2f}) is {word} than the Project 2 model "
                   f"({p2['name']}, {p2['macro_f1']:.2f}). "
                   + ("The neural network did not beat the simpler model on this data. " if d < 0 else "")
                   + (f"It is still above the baseline that always guesses the most common class ({base['macro_f1']:.2f})."
                      if mlp["macro_f1"] > base["macro_f1"] + 0.02 else
                      f"It is not clearly better than the baseline that always guesses the most common class ({base['macro_f1']:.2f})."))

    bd = mlp["balanced_accuracy"] - p2["balanced_accuracy"]
    if bd > 0.02:
        out.append(f"Balanced accuracy is higher for the MLP ({mlp['balanced_accuracy']:.2f} vs {p2['balanced_accuracy']:.2f}): "
                   "it finds more hours of the rare classes, but it also makes more false alarms, which macro F1 counts.")
    elif bd < -0.02:
        out.append(f"Balanced accuracy is also lower for the MLP ({mlp['balanced_accuracy']:.2f} vs {p2['balanced_accuracy']:.2f}).")

    gap = tune["best_cv_macro_f1"] - mlp["macro_f1"]
    if gap > 0.05:
        out.append(f"The cross-validation score ({tune['best_cv_macro_f1']:.2f}) was higher than the test score "
                   f"({mlp['macro_f1']:.2f}). Each fold's score was taken at its best epoch, chosen on that same fold, "
                   "so the cross-validation number is optimistic; the test score is the honest one.")
    elif gap < -0.05:
        out.append(f"The test score ({mlp['macro_f1']:.2f}) is higher than the cross-validation score "
                   f"({tune['best_cv_macro_f1']:.2f}), so the test period happened to be easier than the validation folds.")
    else:
        out.append(f"Cross-validation ({tune['best_cv_macro_f1']:.2f}) and test ({mlp['macro_f1']:.2f}) macro F1 are close.")

    if mlp["accuracy"] < base["accuracy"]:
        out.append(f"The MLP's accuracy ({mlp['accuracy'] * 100:.0f}%) is below the baseline's ({base['accuracy'] * 100:.0f}%), "
                   "because the baseline always guesses the most common class, which is right on many test hours. "
                   "The MLP was trained with class weights to care about every class, not to maximise accuracy.")

    cm = mlp["confusion"]
    actual = [sum(r) for r in cm]
    predicted = [sum(r[j] for r in cm) for j in range(len(cm))]
    names = [p["class"] for p in mlp["per_class"]]
    over = max(range(len(cm)), key=lambda j: predicted[j] / max(actual[j], 1))
    if predicted[over] > 1.5 * actual[over]:
        out.append(f"It over-predicts \"{names[over]}\": it gives that label to {predicted[over]:,} test hours, but only "
                   f"{actual[over]:,} really are (precision {mlp['per_class'][over]['precision']:.2f}).")
    for j, p in enumerate(mlp["per_class"]):
        if actual[j] > 0 and p["recall"] < 0.10:
            out.append(f"It almost never predicts \"{names[j]}\": it finds only {p['recall'] * 100:.0f}% of the "
                       f"{actual[j]:,} test hours in that class.")

    f = tune["best_fold_f1s"]
    if max(f) - min(f) > 0.10:
        out.append(f"The cross-validation score changes a lot from fold to fold ({min(f):.2f} to {max(f):.2f}, "
                   f"± {tune['best_cv_std']:.2f}). The folds are in time order, so the model works much better in some "
                   "periods than in others, and one average number hides that.")
    if months_unseen:
        months = " and ".join([", ".join(months_unseen[:-1]), months_unseen[-1]]) if len(months_unseen) > 1 \
            else months_unseen[0]
        out.append(f"The test months {months} never appear in the training data (only about one year "
                   "exists), so the model must predict a part of the year it has never seen.")
    return out


def build() -> dict:
    for p in (dc.METRICS_PATH, dc.TUNING_PATH):
        if not p.exists():
            raise FileNotFoundError(f"{p.name} not found - run  python run_dl.py  first")
    m = json.loads(dc.METRICS_PATH.read_text(encoding="utf-8"))
    tune = json.loads(dc.TUNING_PATH.read_text(encoding="utf-8"))
    t = m["test"]

    months_unseen = []
    if mc.METRICS_PATH.exists():          # Project 2 metrics: same split, has the unseen months
        p2m = json.loads(mc.METRICS_PATH.read_text(encoding="utf-8"))
        if f"{p2m['data']['test_start']} to {p2m['data']['test_end']}" == m["data"]["same_test_period_as_project2"]:
            months_unseen = p2m["data"].get("months_unseen", [])

    r3 = lambda v: round(float(v), 3)
    score = lambda s: {"accuracy": r3(s["accuracy"]), "macro_f1": r3(s["macro_f1"]),
                       "balanced_accuracy": r3(s["balanced_accuracy"])}
    p2 = {"name": t["project2_best"]["name"], **score(t["project2_best"]["test"])}
    mlp = {**score(t["mlp"]), "per_class": t["mlp"]["per_class"], "confusion": t["mlp"]["confusion"]}
    base = score(t["baseline"])
    bp = tune["best_params"]

    return {
        "generated": m["generated"],
        "versions": {"torch": m["torch_version"], "mlflow": m["mlflow_version"], "sklearn": m["sklearn_version"]},
        "data": {**m["data"], "months_unseen": months_unseen},
        "comparison": [
            {"model": "Baseline (most frequent class)", "short": "Baseline", "kind": "baseline", **base},
            {"model": f"Project 2: {p2['name']}", "short": "Project 2", "kind": "p2", **{k: p2[k] for k in base}},
            {"model": "Project 3: PyTorch MLP", "short": "Project 3 MLP", "kind": "mlp", **{k: mlp[k] for k in base}},
        ],
        "tuning": {
            "n_trials": tune["n_trials"], "n_complete": tune["n_complete"], "n_pruned": tune["n_pruned"],
            "best_trial": tune["best_trial"], "cv_macro_f1": r3(tune["best_cv_macro_f1"]),
            "cv_std": r3(tune["best_cv_std"]), "fold_f1s": [r3(x) for x in tune["best_fold_f1s"]],
            "cv_splits": tune["cv"]["splits"], "cv_gap_hours": tune["cv"]["gap_hours"],
            "best_params": {"layers": bp["n_layers"], "hidden_size": bp["hidden_size"],
                            "dropout": round(bp["dropout"], 2), "lr": float(f"{bp['lr']:.2g}"),
                            "weight_decay": float(f"{bp['weight_decay']:.2g}"), "batch_size": bp["batch_size"]},
            "final_epochs": m["final"]["epochs"],
        },
        "trials": [{"number": x["number"], "state": x["state"],
                    "value": r3(x["value"]) if x["value"] is not None else None,
                    "folds": len(x["fold_f1s"] or []),
                    "params": {"layers": x["params"]["n_layers"], "size": x["params"]["hidden_size"],
                               "dropout": round(x["params"]["dropout"], 2), "lr": float(f"{x['params']['lr']:.2g}"),
                               "batch": x["params"]["batch_size"]}} for x in tune["trials"]],
        "classes": [p["class"] for p in t["mlp"]["per_class"]],
        "per_class": [{**p, "precision": r3(p["precision"]), "recall": r3(p["recall"]), "f1": r3(p["f1"])}
                      for p in t["mlp"]["per_class"]],
        "confusion": t["mlp"]["confusion"],
        "mlflow": mlflow_info(),
        "findings": findings(mlp, p2, base, tune, m["data"], months_unseen),
    }


def main():
    data = build()
    WEB_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    WEB_DATA_PATH.write_text("window.DL_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                             encoding="utf-8")
    print(f"Deep-learning page data written: {WEB_DATA_PATH} ({WEB_DATA_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"EXPORT FAILED: {e}")
        sys.exit(1)
