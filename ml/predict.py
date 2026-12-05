"""Use the SAVED pipeline to predict PM2.5 severity for an hour in the database.

    python -m ml.predict --when "2026-01-15 07:00"

The saved file contains the preprocessing AND the model, so it only needs the raw weather
columns. The model also uses the weather of the previous 24-72 hours, so it looks the hour up
in the database (which has that history) instead of asking you to type 20 numbers.
In Python you can call  predict(rows)  with any DataFrame that has the columns in ml_config.FEATURES.
"""
import argparse
import sys

import joblib
import pandas as pd

from . import data
from . import ml_config as mc


def load_model():
    if not mc.MODEL_PATH.exists():
        raise FileNotFoundError(f"{mc.MODEL_PATH.name} not found - run  python run_ml.py  first")
    return joblib.load(mc.MODEL_PATH)


def predict(rows: pd.DataFrame, model=None) -> pd.DataFrame:
    """rows needs the columns in ml_config.FEATURES. Returns the class + probability of each class."""
    model = model or load_model()
    X = rows[mc.FEATURES]
    out = pd.DataFrame({"predicted_class": model.predict(X)}, index=rows.index)
    if hasattr(model, "predict_proba"):
        proba = pd.DataFrame(model.predict_proba(X), columns=model.classes_, index=rows.index)
        out = out.join(proba[[c for c in mc.CLASS_NAMES if c in proba.columns]].round(3))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--when", required=True, help='an hour in the database, e.g. "2026-01-15 07:00"')
    a = p.parse_args()

    df = data.add_severity(data.load_from_database())
    when = pd.Timestamp(a.when).floor("h")
    row = df[df["time"] == when]
    if row.empty:
        raise ValueError(f"{when} is not in the database ({df['time'].min()} to {df['time'].max()})")
    train, test = data.chronological_split(df)
    res = predict(row).iloc[0]
    r = row.iloc[0]
    print(f"Hour: {when:%d %b %Y %H:%M}  |  temperature {r['temperature_2m']:.1f} C, humidity {r['relative_humidity_2m']:.0f}%, "
          f"wind {r['wind_speed_10m']:.1f} km/h")
    print(f"Predicted PM2.5 severity: {res['predicted_class']}")
    for c in mc.CLASS_NAMES:
        if c in res.index:
            print(f"  {c:<18} {res[c] * 100:5.1f}%")
    print(f"Actual: {r['severity']} (PM2.5 = {r['pm2_5']:.1f} ug/m3)")
    where = "in the TEST period (the model never saw it)" if when >= test["time"].min() else \
            "in the TRAINING data (the model has seen it, so this is not a fair test)"
    print(f"Note: this hour is {where}.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"PREDICT FAILED: {e}")
        sys.exit(1)
