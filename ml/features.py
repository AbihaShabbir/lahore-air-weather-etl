"""STEP 2: preprocessing, built with scikit-learn's ColumnTransformer.

Why a ColumnTransformer? Different columns need different treatment:
  * temperature, humidity, wind, pressure, and the 24-72 h weather averages
                                           -> fill missing values, then scale
  * rain and 24-72 h rain totals (many zeros, a few huge values)
                                           -> fill, log(1+x), then scale
  * hour and month                         -> are circles, not lines (hour 23 is next to
                                              hour 0), so we turn each into sin and cos
All of it lives INSIDE the Pipeline, so it is learned from the training data only and
re-used unchanged on new data. That is what prevents data leakage.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import ml_config as mc


def cyclical(x, period):
    """value -> [sin, cos] so that the end of the cycle touches its start."""
    x = np.asarray(x, dtype=float)
    angle = 2 * np.pi * x / period
    return np.hstack([np.sin(angle), np.cos(angle)])


def build_preprocessor(use_recent=True, use_hour=True, use_month=True) -> ColumnTransformer:
    smooth = mc.WEATHER_FEATURES + ([c for c in mc.RECENT_FEATURES if c not in mc.RECENT_RAIN]
                                    if use_recent else [])
    rainy = [mc.RAIN_FEATURE] + (mc.RECENT_RAIN if use_recent else [])
    parts = [
        ("weather", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), smooth),
        ("rain", Pipeline([("fill", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(np.log1p)),
                           ("scale", StandardScaler())]), rainy),
    ]
    if use_hour:
        parts.append(("hour", FunctionTransformer(cyclical, kw_args={"period": 24}), ["hour"]))
    if use_month:
        parts.append(("month", FunctionTransformer(cyclical, kw_args={"period": 12}), ["month"]))
    return ColumnTransformer(parts, remainder="drop")


def build_pipeline(estimator, use_recent=True, use_hour=True, use_month=True) -> Pipeline:
    """preprocessing + model in ONE object: pipe.fit(X, y) / pipe.predict(X)."""
    return Pipeline([("prep", build_preprocessor(use_recent, use_hour, use_month)),
                     ("model", estimator)])
