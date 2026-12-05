"""STEP 4: train, tune, evaluate, explain and save.

    python run_ml.py            (runs this and then writes the website data)

What happens, in order:
  1. read the table from the database, create the severity class, split by time
  2. for every candidate model: tune it with cross-validation on the TRAINING data only
  3. pick the best model by cross-validation score (never by test score)
  4. score every model once on the held-out test set
  5. explain the best model (confusion matrix, permutation importance, feature sets)
  6. save charts, tables, findings, metrics.json and the pipeline (joblib)
"""
import json
import sys
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, TimeSeriesSplit,
                                     cross_val_score)

import config
from . import data, features, models, plots
from . import ml_config as mc

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    pass


# ------------------------------------------------------------------ evaluation
def evaluate(pipe, X, y) -> dict:
    """All the numbers for one fitted pipeline on one data set."""
    pred = pipe.predict(X)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=mc.CLASS_NAMES, zero_division=0)
    cm = confusion_matrix(y, pred, labels=mc.CLASS_NAMES)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class": [{"class": c, "precision": float(p[i]), "recall": float(r[i]),
                       "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(mc.CLASS_NAMES)],
        "confusion": cm.tolist(),
    }, pred


def clean_params(params: dict) -> dict:
    return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
            for k, v in params.items()}


def fit_candidate(c, X_train, y_train, cv):
    """Tune one candidate on the training data. Returns (fitted pipeline, info)."""
    pipe = features.build_pipeline(c["estimator"])
    if c["search"] is None:
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        return pipe, {"best_params": {}, "cv_macro_f1": float(np.nanmean(scores)),
                      "cv_std": float(np.nanstd(scores)), "search": "none"}
    if c["search"] == "grid":
        search = GridSearchCV(pipe, c["params"], cv=cv, scoring="f1_macro", n_jobs=1, refit=True)
        label = "GridSearchCV"
    else:
        search = RandomizedSearchCV(pipe, c["params"], n_iter=10, cv=cv, scoring="f1_macro",
                                    n_jobs=1, refit=True, random_state=mc.RANDOM_STATE)
        label = "RandomizedSearchCV"
    search.fit(X_train, y_train)
    i = search.best_index_
    return search.best_estimator_, {
        "best_params": clean_params(search.best_params_),
        "cv_macro_f1": float(search.best_score_),
        "cv_std": float(search.cv_results_["std_test_score"][i]),
        "search": label,
        "combos_tried": int(len(search.cv_results_["params"])),
    }


def feature_set_study(best, X_train, y_train, X_test, y_test, cv):
    """Re-train the winning model with fewer inputs, to see what recent weather and time add."""
    best_params = {f"model__{k}": v for k, v in best["info"]["best_params"].items()}
    rows = []
    for name, use_recent, use_hour, use_month in [
            ("Current weather only", False, False, False),
            ("+ recent weather (24-72 h)", True, False, False),
            ("+ hour of day", True, True, False),
            ("+ month (all inputs)", True, True, True)]:
        pipe = features.build_pipeline(clone(best["estimator"]), use_recent, use_hour, use_month)
        pipe.set_params(**best_params)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        res, _ = evaluate(pipe, X_test, y_test)
        rows.append({"name": name, "cv_macro_f1": float(np.nanmean(scores)),
                     "test_macro_f1": res["macro_f1"], "test_accuracy": res["accuracy"]})
    return rows


# ------------------------------------------------------------------ findings
def pct(x):
    return f"{x * 100:.0f}%"


def build_findings(res: dict) -> list:
    best = next(m for m in res["models"] if m["name"] == res["best"])
    base = res["models"][0]
    out = []
    out.append(
        f"Best model (chosen by cross-validation on the training data): {best['name']} "
        f"(CV macro F1 {best['cv_macro_f1']:.2f} ± {best['cv_std']:.2f}). On the final test set it "
        f"reaches accuracy {pct(best['test']['accuracy'])} and macro F1 {best['test']['macro_f1']:.2f}.")
    out.append(
        f"The baseline that always guesses the most common class scores accuracy "
        f"{pct(base['test']['accuracy'])} but macro F1 only {base['test']['macro_f1']:.2f}. "
        f"Macro F1 is the fairer score here because it counts every class equally.")
    better = best["test"]["macro_f1"] - base["test"]["macro_f1"]
    if better > 0.05:
        out.append(
            f"The best model beats the baseline by {better:+.2f} macro F1 on the test set. Weather and time of day "
            f"carry real information about PM2.5 severity, but they do not explain all of it.")
    else:
        out.append(
            f"The best model is only {better:+.2f} macro F1 above the baseline on the test set, so on this data "
            f"weather and time of day say little about PM2.5 severity.")
    gap = best["test"]["macro_f1"] - best["cv_macro_f1"]
    if gap > 0.1:
        out.append(
            "Cross-validation scores are lower than test scores because TimeSeriesSplit starts with a small training "
            "window (the first fold sees only a few weeks) and validates on a later season. The final model "
            "trains on all the training data, so the test score is the better estimate.")
    pc = [r for r in best["test"]["per_class"] if r["support"] > 0]
    if pc:
        easy = max(pc, key=lambda r: r["f1"])
        hard = min(pc, key=lambda r: r["f1"])
        out.append(f"Easiest class: {easy['class']} (F1 {easy['f1']:.2f}). Hardest class: "
                   f"{hard['class']} (F1 {hard['f1']:.2f}, only {hard['support']} test hours).")
    perm = res["permutation"]
    if perm:
        p0 = perm[0]
        line = f"Most important input (permutation importance): {p0['label']}, shuffling it lowers macro F1 by {p0['mean']:.3f}"
        if len(perm) > 1:
            line += f"; next is {perm[1]['label']} ({perm[1]['mean']:.3f})"
        out.append(line + ". This shows what the model uses, not what causes pollution.")
    fs = res["feature_sets"]
    if len(fs) == 4:
        cur, rec, hr, mo = (f["test_macro_f1"] for f in fs)
        out.append(
            f"Inputs step by step (test macro F1): current weather only {cur:.2f}; adding the recent weather of the "
            f"last 24-72 h {rec:.2f}; adding hour of day {hr:.2f}; adding month {mo:.2f}. "
            + ("Recent weather helps. " if rec > cur + 0.03 else "Recent weather changes little. ")
            + ("Month helps." if mo > hr + 0.03 else "Month does not clearly help (with one year of data the model has "
                                                      "seen each month only once)."))
    ranked = sorted([m for m in res["models"] if m["search"] != "none"], key=lambda m: -m["cv_macro_f1"])
    if len(ranked) > 1 and ranked[0]["cv_macro_f1"] - ranked[1]["cv_macro_f1"] < ranked[0]["cv_std"]:
        out.append(
            f"The cross-validation gap between the best two models ({ranked[0]['name']} and {ranked[1]['name']}) is "
            f"smaller than the fold-to-fold spread (± {ranked[0]['cv_std']:.2f}), so we cannot say that one is truly better "
            f"than the other on this small dataset.")
    if best["test"]["accuracy"] < base["test"]["accuracy"]:
        out.append(
            f"The best model's accuracy ({pct(best['test']['accuracy'])}) is below the baseline's "
            f"({pct(base['test']['accuracy'])}) because the baseline always guesses the most common class, which is "
            f"right on more than half of the test hours. Macro F1 and balanced accuracy "
            f"({pct(best['test']['balanced_accuracy'])} vs {pct(base['test']['balanced_accuracy'])}) show the model is more useful.")
    d = res["data"]
    if d["months_unseen"]:
        out.append(f"The data covers about {d['span_days']} days, so the test months ({', '.join(d['months_unseen'])}) "
                   f"never appear in the training set. The model must predict a part of the year it has not seen, "
                   f"which is a hard but honest test.")
    return out


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    print("Reading the database ...")
    df, train, test = data.get_data()
    X_train, y_train = train[mc.FEATURES], train["severity"]
    X_test, y_test = test[mc.FEATURES], test["severity"]
    classes = data.class_table(train, test)
    train_months = sorted(train["time"].dt.strftime("%b %Y").unique(), key=lambda s: pd.to_datetime(s))
    test_months = sorted(test["time"].dt.strftime("%b %Y").unique(), key=lambda s: pd.to_datetime(s))
    unseen_m = sorted(set(test["month"]) - set(train["month"]))
    unseen = [pd.Timestamp(2000, m, 1).strftime("%B") for m in unseen_m]
    print(f"  {len(df):,} rows | train {len(train):,} ({train['time'].min():%d %b %Y} to {train['time'].max():%d %b %Y}) "
          f"| test {len(test):,} ({test['time'].min():%d %b %Y} to {test['time'].max():%d %b %Y})")
    print(classes[["class", "pm25_range", "train", "test"]].to_string(index=False))
    if (classes["train"] < 30).any():
        small = ", ".join(classes.loc[classes["train"] < 30, "class"])
        print(f"  WARNING: very few training rows for: {small}. Scores for that class will be unreliable.")

    cv = TimeSeriesSplit(n_splits=mc.CV_SPLITS, gap=mc.CV_GAP)
    results = []
    for c in models.candidates():
        s = time.time()
        pipe, info = fit_candidate(c, X_train, y_train, cv)
        test_res, pred = evaluate(pipe, X_test, y_test)
        results.append({"name": c["name"], "estimator": c["estimator"], "pipe": pipe, "pred": pred,
                        "info": info, "test": test_res})
        print(f"  {c['name']:<32} CV F1 {info['cv_macro_f1']:.3f} | test F1 {test_res['macro_f1']:.3f} "
              f"| test acc {test_res['accuracy']:.3f}  ({time.time() - s:.0f}s)")

    # choose by cross-validation, NOT by test score
    real = [r for r in results if r["info"]["search"] != "none"]
    best = max(real, key=lambda r: r["info"]["cv_macro_f1"])
    print(f"Best by cross-validation: {best['name']}")

    print("Explaining the best model ...")
    perm = permutation_importance(best["pipe"], X_test, y_test, scoring="f1_macro",
                                  n_repeats=mc.PERM_REPEATS, random_state=mc.RANDOM_STATE, n_jobs=1)
    perm_df = pd.DataFrame({"feature": mc.FEATURES, "label": [mc.FEATURE_LABELS[f] for f in mc.FEATURES],
                            "mean": perm.importances_mean, "std": perm.importances_std}
                           ).sort_values("mean", ascending=False).reset_index(drop=True)
    fsets = feature_set_study(best, X_train, y_train, X_test, y_test, cv)

    res = {
        "generated": datetime.now().strftime("%d %b %Y"),
        "sklearn_version": sklearn.__version__,
        "data": {
            "rows": len(df), "train_rows": len(train), "test_rows": len(test),
            "span_days": int((df["time"].max() - df["time"].min()).days) + 1,
            "train_start": f"{train['time'].min():%d %b %Y}", "train_end": f"{train['time'].max():%d %b %Y}",
            "test_start": f"{test['time'].min():%d %b %Y}", "test_end": f"{test['time'].max():%d %b %Y}",
            "gap_hours": mc.GAP_HOURS, "months_train": train_months, "months_test": test_months,
            "months_unseen": unseen,
        },
        "classes": [{"name": r["class"], "range": r["pm25_range"], "epa": mc.CLASS_EPA[i],
                     "train": r["train"], "test": r["test"],
                     "train_pct": r["train_pct"], "test_pct": r["test_pct"]}
                    for i, r in classes.iterrows()],
        "features": [{"name": f, "label": mc.FEATURE_LABELS[f]} for f in mc.FEATURES],
        "cv": {"splits": mc.CV_SPLITS, "gap": mc.CV_GAP, "scoring": "macro F1"},
        "models": [{"name": r["name"], **r["info"], "test": r["test"]} for r in results],
        "best": best["name"],
        "feature_sets": fsets,
        "permutation": perm_df.round(4).to_dict("records"),
    }
    res["findings"] = build_findings(res)

    # ---- save everything
    mc.ML_OUT.mkdir(parents=True, exist_ok=True)
    mc.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    plots.class_distribution(classes)
    plots.model_comparison(res["models"])
    best_res = next(m for m in res["models"] if m["name"] == best["name"])
    plots.confusion(best_res["test"]["confusion"], best["name"])
    plots.permutation(perm_df)
    plots.feature_sets(fsets, res["models"][0]["test"]["macro_f1"])
    plots.test_timeline(test, best["pred"])

    pd.DataFrame([{"model": m["name"], "search": m["search"], "cv_macro_f1": round(m["cv_macro_f1"], 4),
                   "cv_std": round(m["cv_std"], 4), "test_accuracy": round(m["test"]["accuracy"], 4),
                   "test_balanced_accuracy": round(m["test"]["balanced_accuracy"], 4),
                   "test_macro_f1": round(m["test"]["macro_f1"], 4),
                   "best_params": json.dumps(m["best_params"])} for m in res["models"]]
                  ).to_csv(mc.ML_OUT / "model_comparison.csv", index=False)
    pd.DataFrame(best_res["test"]["per_class"]).round(4).to_csv(
        mc.ML_OUT / "classification_report.csv", index=False)
    perm_df.round(4).to_csv(mc.ML_OUT / "permutation_importance.csv", index=False)
    pd.DataFrame(fsets).round(4).to_csv(mc.ML_OUT / "feature_sets.csv", index=False)
    classes.to_csv(mc.ML_OUT / "class_distribution.csv", index=False)
    (mc.ML_OUT / "ml_findings.md").write_text(
        "# Project 2 findings: predicting PM2.5 severity from weather\n\n"
        + "\n".join(f"- {f}" for f in res["findings"]) + "\n", encoding="utf-8")
    mc.METRICS_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    joblib.dump(best["pipe"], mc.MODEL_PATH, compress=3)
    mc.MODEL_INFO_PATH.write_text(json.dumps({
        "model": best["name"], "best_params": best["info"]["best_params"],
        "classes": mc.CLASS_NAMES, "class_ranges_pm25": mc.CLASS_RANGES, "features": mc.FEATURES,
        "trained_on": f"{res['data']['train_start']} to {res['data']['train_end']}",
        "test_macro_f1": round(best_res["test"]["macro_f1"], 4),
        "scikit_learn_version": sklearn.__version__,
        "note": "Load with ml/predict.py from the project folder (the saved pipeline uses ml/features.py).",
    }, indent=2), encoding="utf-8")

    print(f"\nSaved: charts + tables in {mc.ML_OUT}")
    print(f"Saved: model in {mc.MODEL_PATH}")
    print("\nFindings:")
    for f in res["findings"]:
        print(" -", f)
    print(f"\nDone in {time.time() - t0:.0f}s")
    return res


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ML TRAINING FAILED: {e}")
        sys.exit(1)
