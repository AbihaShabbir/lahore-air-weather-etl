# Lahore Air Quality + Weather: ETL + EDA Pipeline

Programming for AI, Project 1. Group: 2025-AI-254, 2025-AI-255, 2025-AI-260.

## Run it

```bash
pip install -r requirements.txt      # once
python run_all.py                    # all 5 stages, needs internet
```

`python run_all.py --skip-extract` reuses the JSON already in `raw/` (no internet needed).
If one stage fails, run just that file, e.g. `python transform.py`.

To see the website on your own computer, double-click `web/index.html` after the run.
To see the EDA as a notebook, open `eda_notebook.ipynb` in VS Code and click **Run All**.

## Configuration (.env)

API settings are read by a `Settings` class in `config.py` (pydantic-settings): the two Open-Meteo URLs, latitude, longitude, timezone, start/end date and an optional API key.
Every setting has a default equal to the normal project value, so the pipeline runs with **no** `.env` file (GitHub Actions has none).
To change a value, copy `.env.example` to `.env` and edit it, e.g. `LATITUDE=31.52`. Environment variables of the same name also work.
`OPEN_METEO_API_KEY` is empty by default (the free API needs no key); if you set it, `extract.py` sends it as the `apikey` parameter.
`.env` is in `.gitignore` and is never committed; `.env.example` is.

## The pipeline

```
Open-Meteo APIs -> raw/*.json -> pandas tables -> Pydantic check -> SQLite -> EDA charts -> website
   extract.py                     transform.py      schema.py       load.py    eda.py     export_web_data.py
```

| File | Job |
|---|---|
| `config.py` | All settings: location, dates, URLs, variables, WHO limits |
| `extract.py` | Calls the two APIs (with retries), saves the raw JSON unchanged |
| `transform.py` | JSON to DataFrames, merge on time, remove duplicates, fill short gaps (up to 3 h), drop rows missing PM/weather |
| `schema.py` | Pydantic rules per row (e.g. humidity 0-100, PM2.5 >= 0) |
| `load.py` | Writes valid rows to `lahore_air_weather.db`, table `air_weather` |
| `eda.py` | Reads the DB back, makes charts/tables in `outputs/` and `findings.md` |
| `eda_notebook.ipynb` | Same EDA, step by step |
| `export_web_data.py` | Summarizes the DB into `web/data.js` for the website |
| `make_report.py` | Builds report.docx from the results (python make_report.py) |
| `web/` | The website: `index.html`, `style.css`, `app.js`, `data.js` (plain HTML/CSS/JS) |
| `tests/make_sample_data.py` | FAKE data for testing only |

## Outputs

- `raw/`: untouched API responses
- `processed/`: `clean_air_weather.csv`, `rejected_rows.csv` (rows Pydantic refused, with the reason), `transform_report.json`
- `outputs/`: 8 charts, `summary_stats.csv`, `missing_values.csv`, `daily_pm_vs_who.csv`, `findings.md`
- `web/data.js`: the numbers the website draws

## Automatic refresh

The date range is rolling: `END_DATE` is today minus 6 days (the weather archive lags about 5 days) and `START_DATE` is 364 days before that, so every run covers the latest 365 days. To pin dates, set the environment variables, e.g. in PowerShell `$env:START_DATE = "2025-11-01"; $env:END_DATE = "2026-10-31"`.

`.github/workflows/refresh.yml` is a GitHub Actions job that runs once a day at 02:30 UTC (or on demand from the **Actions** tab with **Run workflow**). It installs the packages, runs `python run_all.py`, and commits only `web/data.js` and `outputs/findings.md` if they changed. That push makes Vercel redeploy the site. If the `VERCEL_DEPLOY_HOOK` repository secret is set, the job also calls that hook to force a redeploy.

This is a scheduled batch job, not real-time: the website shows data up to about 6 days ago and changes at most once a day. If any stage fails, nothing is committed and the site keeps the last good data. The failed run shows up in red on the Actions tab.

## Design choices

- **Why two APIs?** Air quality and weather are separate Open-Meteo services; they share timestamps, so they merge on `time`.
- **Same timezone in both calls** (Asia/Karachi), otherwise the hours would not line up.
- **Short gaps (<= 3 h) are interpolated, long gaps are not.** Estimating a few hours is safe; inventing a day is not.
- **Pydantic validates every row.** Bad rows are saved to `rejected_rows.csv`, not silently lost.
- **WHO limits** (2021 daily guideline): PM2.5 = 15, PM10 = 45 ug/m3. A day counts only if it has 18+ hourly readings.
- **Correlation is not causation.** The findings say "association".
- **The air quality data is modeled (CAMS), not measured by sensors.** This is stated as a limitation on the website.

## Project 2: scikit-learn ML pipeline (`ml/`)

Same dataset, same database. The ML stage predicts the **PM2.5 severity class** of each hour (4 classes from the US EPA Air Quality Index breakpoints) from the weather (now and over the previous 24-72 hours) and the time of day.

```bash
pip install -r requirements.txt
python run_all.py          # Project 1, if you have not run it yet
python run_ml.py           # Project 2: train, evaluate, save model, write website data
python -m ml.predict --when "2026-01-15 07:00"   # predicts one hour of the database and shows the actual class
```

Open `web/model.html` after the run to see the model page (it links back to the dashboard).

| File | Job |
|---|---|
| `ml/ml_config.py` | Classes and thresholds, features, split sizes, paths |
| `ml/data.py` | Reads the table from the database, adds recent-weather features (past 24-72 h only), makes the class label, splits by time |
| `ml/features.py` | `ColumnTransformer` preprocessing + `build_pipeline()` |
| `ml/models.py` | Baseline, logistic regression, random forest, gradient boosting and their search settings |
| `ml/train.py` | Tunes (GridSearchCV / RandomizedSearchCV + TimeSeriesSplit), evaluates, explains, saves |
| `ml/plots.py` | The 6 charts in `outputs/ml/` |
| `ml/export_ml_web.py` | Writes `web/ml_data.js` for the model page |
| `ml/predict.py` | Loads `models/pm25_severity_pipeline.joblib` and classifies an hour of the database |
| `run_ml.py` | Runs train + export |
| `web/model.html`, `model.js`, `model.css` | The model page |

Outputs: `outputs/ml/` (charts, `model_comparison.csv`, `classification_report.csv`, `permutation_importance.csv`, `ml_findings.md`, `metrics.json`) and `models/` (the saved pipeline).

Design choices (be ready to explain these):
- **Split by time, not at random.** The newest 20% of hours are the test set (24 h gap), used once. Random splitting would leak neighbouring hours.
- **TimeSeriesSplit** inside the training data, so validation is always later than training.
- **Pollutant columns are not inputs**, otherwise the model reads the answer.
- **Recent-weather features** (24-72 h averages and totals) because smog builds up over days and rain washes it out. They look only backwards in time, so nothing leaks from the future.
- **Everything is inside one Pipeline**, so scaling and imputing are learned from training data only (no leakage) and the saved file can be reused as is.
- **Class weights** because the classes are not equally common.
- **Macro F1** is the main score (accuracy alone is misleading when classes are unbalanced). The model is chosen by cross-validation, never by the test score.
- **Honest limits:** about one year of data (each season seen once), modeled air quality, no emission data. Importance is not causation.

## Project 3: PyTorch + Optuna + MLflow (`dl/`)

Same data, classes, features and train/test split as Project 2. Use the Project 3 venv (`D:\pfai-venv\Scripts\python.exe`).

```bash
python run_dl.py                                   # Optuna tuning (time-series CV on training data) + final model + test score + MLflow registry
python -m dl.predict --when "2026-10-15 07:00"     # predicts one hour with the registered model pm25-severity-mlp
mlflow ui --backend-store-uri sqlite:///mlflow.db  # then open http://127.0.0.1:5000
```

- `dl/tune.py`: Optuna (TPE, MedianPruner) over layers, size, dropout, learning rate, weight decay and batch size, scored by 4-fold `TimeSeriesSplit` (24 h gap). Each trial is a child MLflow run under "optuna-study".
- `dl/final.py`: retrains the best settings on all training data, scores the test set once, compares with the baseline and Project 2, and registers the model. Results: `outputs/dl/` (metrics.json, comparison.csv, charts).
- `python -m dl.run_one` trains one MLP with default settings (Step 2). `mlflow.db`, `mlruns/` and `mlartifacts/` are local only (`.gitignore`).
