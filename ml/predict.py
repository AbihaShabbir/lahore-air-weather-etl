"""Use the SAVED pipeline to predict PM2.5 severity for new weather.

    python -m ml.predict --temp 8 --humidity 90 --wind 3 --pressure 1020 --rain 0 --hour 6 --month 1

The saved file already contains the preprocessing AND the model, so we only give it raw
weather values (this is the point of using a Pipeline + joblib).
"""
import argparse
import sys

import joblib
import pandas as pd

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
    p.add_argument("--temp", type=float, required=True, help="temperature, degrees C")
    p.add_argument("--humidity", type=float, required=True, help="relative humidity, 0-100 %%")
    p.add_argument("--wind", type=float, required=True, help="wind speed, km/h")
    p.add_argument("--pressure", type=float, required=True, help="surface pressure, hPa")
    p.add_argument("--rain", type=float, default=0.0, help="precipitation, mm (default 0)")
    p.add_argument("--hour", type=int, required=True, help="hour of day, 0-23")
    p.add_argument("--month", type=int, required=True, help="month number, 1-12")
    a = p.parse_args()
    row = pd.DataFrame([{"temperature_2m": a.temp, "relative_humidity_2m": a.humidity,
                         "wind_speed_10m": a.wind, "surface_pressure": a.pressure,
                         "precipitation": a.rain, "hour": a.hour, "month": a.month}])
    res = predict(row).iloc[0]
    print(f"Predicted PM2.5 severity: {res['predicted_class']}")
    for c in mc.CLASS_NAMES:
        if c in res.index:
            print(f"  {c:<18} {res[c] * 100:5.1f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"PREDICT FAILED: {e}")
        sys.exit(1)
