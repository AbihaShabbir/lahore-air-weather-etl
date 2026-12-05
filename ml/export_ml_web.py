"""STEP 5: turn the ML results into web/ml_data.js for the website's model page.

Reads outputs/ml/metrics.json (written by train.py). The page (web/model.html) is plain
HTML/CSS/JS, like the Project 1 dashboard: no server, no library.
"""
import json
import sys

from . import ml_config as mc


def build() -> dict:
    if not mc.METRICS_PATH.exists():
        raise FileNotFoundError("outputs/ml/metrics.json not found - run  python run_ml.py  first")
    r = json.loads(mc.METRICS_PATH.read_text(encoding="utf-8"))
    best = next(m for m in r["models"] if m["name"] == r["best"])
    return {
        "generated": r["generated"],
        "data": r["data"],
        "classes": r["classes"],
        "features": r["features"],
        "cv": r["cv"],
        "best": r["best"],
        "models": [{"name": m["name"], "search": m["search"], "best_params": m["best_params"],
                    "cv_macro_f1": round(m["cv_macro_f1"], 3), "cv_std": round(m["cv_std"], 3),
                    "accuracy": round(m["test"]["accuracy"], 3),
                    "balanced_accuracy": round(m["test"]["balanced_accuracy"], 3),
                    "macro_f1": round(m["test"]["macro_f1"], 3)} for m in r["models"]],
        "per_class": [{**p, "precision": round(p["precision"], 3), "recall": round(p["recall"], 3),
                       "f1": round(p["f1"], 3)} for p in best["test"]["per_class"]],
        "confusion": best["test"]["confusion"],
        "permutation": r["permutation"],
        "feature_sets": [{**f, "cv_macro_f1": round(f["cv_macro_f1"], 3),
                          "test_macro_f1": round(f["test_macro_f1"], 3),
                          "test_accuracy": round(f["test_accuracy"], 3)} for f in r["feature_sets"]],
        "findings": r["findings"],
    }


def main():
    data = build()
    mc.WEB_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    mc.WEB_DATA_PATH.write_text("window.ML_DATA = " + json.dumps(data, ensure_ascii=False,
                                                                 separators=(",", ":")) + ";\n",
                                encoding="utf-8")
    print(f"Model page data written: {mc.WEB_DATA_PATH} ({mc.WEB_DATA_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"EXPORT FAILED: {e}")
        sys.exit(1)
