"""Settings for the machine-learning stage (Project 2). Change things here.

Paths come from the Project 1 config.py, so the ML stage reads the SAME database
that load.py wrote.
"""
import numpy as np

import config

# ---- where things are saved ------------------------------------------------
ML_OUT = config.OUTPUT_DIR / "ml"                  # charts + tables
MODEL_DIR = config.BASE / "models"                 # the saved pipeline (joblib)
MODEL_PATH = MODEL_DIR / "pm25_severity_pipeline.joblib"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"
METRICS_PATH = ML_OUT / "metrics.json"
WEB_DATA_PATH = config.BASE / "web" / "ml_data.js"

# ---- the prediction problem --------------------------------------------------
# Target: how bad is PM2.5 in this hour? We use the US EPA Air Quality Index
# categories for PM2.5 (2024 breakpoints, ug/m3). The two cleanest categories are
# merged ("Good" is almost never seen in Lahore) and so are the two worst, so every
# class has enough rows to learn from.
TARGET_COL = "pm2_5"
CLASS_NAMES = ["Good/Moderate", "Sensitive groups", "Unhealthy", "Very unhealthy+"]
CLASS_EDGES = [-np.inf, 35.5, 55.5, 125.5, np.inf]       # lower edge of each class
CLASS_RANGES = ["below 35.5", "35.5 to 55.4", "55.5 to 125.4", "125.5 and above"]
CLASS_EPA = ["Good + Moderate", "Unhealthy for Sensitive Groups", "Unhealthy",
             "Very Unhealthy + Hazardous"]

# ---- features (inputs) -------------------------------------------------------
# Pollutant columns are NOT inputs: PM10, CO etc. move together with PM2.5, so
# using them would let the model "read the answer" instead of learning from weather.
WEATHER_FEATURES = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                    "surface_pressure"]
RAIN_FEATURE = "precipitation"            # skewed, so it gets a log transform
# "Recent weather": what the weather did over the previous 24-72 hours (only the past,
# never the future). Smog builds up when wind stays weak for days and is washed out by rain,
# so a single hour of weather is not enough.
RECENT_FEATURES = ["wind_mean_24h", "wind_mean_72h", "rain_sum_24h", "rain_sum_72h",
                   "temp_mean_24h", "temp_range_24h", "humidity_mean_24h", "pressure_change_24h"]
RECENT_RAIN = ["rain_sum_24h", "rain_sum_72h"]        # skewed like rain, so also log-transformed
TIME_FEATURES = ["hour", "month"]         # made from the timestamp
FEATURES = WEATHER_FEATURES + [RAIN_FEATURE] + RECENT_FEATURES + TIME_FEATURES

FEATURE_LABELS = {"temperature_2m": "Temperature", "relative_humidity_2m": "Humidity",
                  "wind_speed_10m": "Wind speed", "surface_pressure": "Pressure",
                  "precipitation": "Rain", "hour": "Hour of day", "month": "Month",
                  "wind_mean_24h": "Wind, 24 h avg", "wind_mean_72h": "Wind, 72 h avg",
                  "rain_sum_24h": "Rain, 24 h total", "rain_sum_72h": "Rain, 72 h total",
                  "temp_mean_24h": "Temp, 24 h avg", "temp_range_24h": "Temp range, 24 h",
                  "humidity_mean_24h": "Humidity, 24 h avg", "pressure_change_24h": "Pressure change, 24 h"}

# ---- how we split and validate -------------------------------------------------
RANDOM_STATE = 42
TEST_FRACTION = 0.20      # the most recent 20% of hours = final test set
GAP_HOURS = 24            # hours thrown away between train and test (no neighbours leak)
CV_SPLITS = 4             # TimeSeriesSplit folds inside the training data
CV_GAP = 24               # same idea inside cross-validation
PERM_REPEATS = 15         # shuffles per feature for permutation importance
