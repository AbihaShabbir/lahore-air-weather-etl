"""STEP 1 of the ML stage: get the data from the DATABASE and prepare it.

    database table -> time-ordered DataFrame -> target class -> train / test split
"""
import sqlite3

import pandas as pd

import config
from . import ml_config as mc


def add_recent_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'what happened in the last 24-72 hours' columns, using only the PAST.

    Each row looks backwards (rolling windows end at that row's own hour), so a row never
    sees the future and nothing leaks from test hours into training.
    """
    d = df.set_index("time")

    def roll(col, window, how):
        return getattr(d[col].rolling(window, min_periods=6), how)().to_numpy()

    out = df.copy()
    out["wind_mean_24h"] = roll("wind_speed_10m", "24h", "mean")
    out["wind_mean_72h"] = roll("wind_speed_10m", "72h", "mean")
    out["rain_sum_24h"] = roll("precipitation", "24h", "sum")
    out["rain_sum_72h"] = roll("precipitation", "72h", "sum")
    out["temp_mean_24h"] = roll("temperature_2m", "24h", "mean")
    out["temp_range_24h"] = roll("temperature_2m", "24h", "max") - roll("temperature_2m", "24h", "min")
    out["humidity_mean_24h"] = roll("relative_humidity_2m", "24h", "mean")
    out["pressure_change_24h"] = (d["surface_pressure"] - d["surface_pressure"].shift(24)).to_numpy()
    return out


def load_from_database() -> pd.DataFrame:
    """Read the table that load.py wrote (Project 1) and add hour, month and recent weather."""
    if not config.DB_PATH.exists():
        raise FileNotFoundError(
            f"{config.DB_PATH.name} not found. Run  python run_all.py  first (Project 1).")
    conn = sqlite3.connect(config.DB_PATH)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {config.TABLE} ORDER BY time", conn,
                               parse_dates=["time"])
    finally:
        conn.close()
    if df.empty:
        raise ValueError("The database table is empty - run the Project 1 pipeline first")
    df = df.sort_values("time").reset_index(drop=True)
    df["hour"] = df["time"].dt.hour
    df["month"] = df["time"].dt.month
    return add_recent_weather(df)


def add_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the PM2.5 number into one of the severity classes (the label to predict)."""
    df = df.dropna(subset=[mc.TARGET_COL]).copy()
    df["severity"] = pd.cut(df[mc.TARGET_COL], bins=mc.CLASS_EDGES,
                            labels=mc.CLASS_NAMES, right=False).astype(str)
    return df


def chronological_split(df: pd.DataFrame):
    """Oldest 80% -> train, newest 20% -> test (with a 24 h gap in between).

    We do NOT shuffle. Shuffling would put hours from the same smoggy night in both
    sets, and the model would look better than it really is. Predicting the FUTURE
    from the PAST is the honest test.
    """
    n_test = int(round(len(df) * mc.TEST_FRACTION))
    cut = len(df) - n_test
    train = df.iloc[: max(0, cut - mc.GAP_HOURS)].copy()
    test = df.iloc[cut:].copy()
    return train, test


def class_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """How many rows of each class are in train and in test."""
    out = pd.DataFrame({
        "class": mc.CLASS_NAMES, "pm25_range": mc.CLASS_RANGES,
        "train": [int((train["severity"] == c).sum()) for c in mc.CLASS_NAMES],
        "test": [int((test["severity"] == c).sum()) for c in mc.CLASS_NAMES],
    })
    out["train_pct"] = (out["train"] / max(len(train), 1) * 100).round(1)
    out["test_pct"] = (out["test"] / max(len(test), 1) * 100).round(1)
    return out


def get_data():
    """Everything the training step needs."""
    df = add_severity(load_from_database())
    train, test = chronological_split(df)
    if len(train) < 200 or len(test) < 50:
        raise ValueError(f"Not enough data to train ({len(train)} train rows, {len(test)} test rows)")
    return df, train, test
