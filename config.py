"""Central settings. Change things here, not inside the other files."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Everything (raw/, processed/, outputs/, the database) lives next to this file.
# ETL_BASE lets you point the pipeline somewhere else (used for testing).
BASE = Path(os.environ.get("ETL_BASE", Path(__file__).resolve().parent))
RAW_DIR = BASE / "raw"
PROCESSED_DIR = BASE / "processed"
OUTPUT_DIR = BASE / "outputs"
DB_PATH = BASE / "lahore_air_weather.db"
TABLE = "air_weather"


class Settings(BaseSettings):
    """API and location settings. Each one can be overridden in a .env file or by an
    environment variable of the same name (case does not matter, e.g. LATITUDE=31.5).
    The defaults are the project's normal values, so no .env file is needed."""
    model_config = SettingsConfigDict(env_file=BASE / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    air_quality_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
    weather_url: str = "https://archive-api.open-meteo.com/v1/archive"

    # Location: Lahore
    latitude: float = 31.5497
    longitude: float = 74.3436
    timezone: str = "Asia/Karachi"  # same timezone in BOTH calls so timestamps line up

    # Date range: empty = a rolling 365 days, so we see Lahore's winter smog AND the
    # cleaner months. END_DATE is 6 days ago because the weather archive API lags about
    # 5 days. Set START_DATE / END_DATE (YYYY-MM-DD) to pin dates.
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    # The free Open-Meteo API needs no key. If one is set it is sent as "apikey".
    open_meteo_api_key: Optional[str] = None

    @field_validator("start_date", "end_date", "open_meteo_api_key", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        return v or None          # "START_DATE=" in .env means "use the default"

    @model_validator(mode="after")
    def _fill_dates(self):
        if not self.end_date:
            self.end_date = (datetime.now(timezone.utc).date() - timedelta(days=6)).isoformat()
        if not self.start_date:
            self.start_date = (datetime.strptime(self.end_date, "%Y-%m-%d").date()
                               - timedelta(days=364)).isoformat()
        return self


settings = Settings()

# Short names used by the rest of the project (same values as settings).
LAT, LON = settings.latitude, settings.longitude
TIMEZONE = settings.timezone
START_DATE, END_DATE = settings.start_date, settings.end_date
AIR_URL, WEATHER_URL = settings.air_quality_url, settings.weather_url

AIR_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone",
            "carbon_monoxide", "sulphur_dioxide"]
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                "surface_pressure", "precipitation"]
VALUE_COLS = AIR_VARS + WEATHER_VARS

# WHO 2021 24-hour air quality guideline levels (ug/m3)
WHO_PM25_DAILY = 15
WHO_PM10_DAILY = 45
