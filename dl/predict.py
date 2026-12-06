"""Use the REGISTERED MLflow model to predict PM2.5 severity for an hour in the database.

    D:\\pfai-venv\\Scripts\\python.exe -m dl.predict --when "2026-10-15 07:00"

Loads models:/pm25-severity-mlp/latest and the preprocessor saved in the same MLflow run,
looks the hour up in the database (the model also needs the previous 24-72 h of weather),
and prints the predicted class, the class probabilities and the actual class.
"""
import argparse
import sys

import joblib
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from mlflow import MlflowClient

from ml import data
from ml import ml_config as mc

from . import dl_config as dc


def load_registered():
    """The latest registered model version + the preprocessor from the run that logged it."""
    mlflow.set_tracking_uri(dc.MLFLOW_URI)
    versions = MlflowClient().search_model_versions(f"name='{dc.REGISTERED_MODEL}'")
    if not versions:
        raise FileNotFoundError(f"No registered model '{dc.REGISTERED_MODEL}' - run  python run_dl.py  first")
    latest = max(versions, key=lambda v: int(v.version))
    model = mlflow.pytorch.load_model(f"models:/{dc.REGISTERED_MODEL}/latest")
    model.eval()
    pre_path = mlflow.artifacts.download_artifacts(run_id=latest.run_id,
                                                   artifact_path="preprocessor/preprocessor.joblib")
    return model, joblib.load(pre_path), latest.version


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--when", required=True, help='an hour in the database, e.g. "2026-10-15 07:00"')
    a = p.parse_args()

    df = data.add_severity(data.load_from_database())
    when = pd.Timestamp(a.when).floor("h")
    row = df[df["time"] == when]
    if row.empty:
        raise ValueError(f"{when} is not in the database ({df['time'].min()} to {df['time'].max()})")

    model, pre, version = load_registered()
    X = pre.transform(row[mc.FEATURES]).astype("float32")
    with torch.no_grad():
        proba = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()[0]
    predicted = mc.CLASS_NAMES[int(proba.argmax())]

    r = row.iloc[0]
    _, test = data.chronological_split(df)
    print(f"Model: {dc.REGISTERED_MODEL} version {version} (PyTorch MLP, from the MLflow registry)")
    print(f"Hour: {when:%d %b %Y %H:%M}  |  temperature {r['temperature_2m']:.1f} C, humidity "
          f"{r['relative_humidity_2m']:.0f}%, wind {r['wind_speed_10m']:.1f} km/h")
    print(f"Predicted PM2.5 severity: {predicted}")
    for c, pr in zip(mc.CLASS_NAMES, proba):
        print(f"  {c:<18} {pr * 100:5.1f}%")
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
