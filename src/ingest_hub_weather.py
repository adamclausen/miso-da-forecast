"""Fetch free Open-Meteo historical & live weather for MISO hub cities:
  - chicago  (ILLINOIS.HUB):   41.8781, -87.6298
  - indy     (INDIANA.HUB):    39.7684, -86.1581
  - nola     (LOUISIANA.HUB):  29.9511, -90.0715

Outputs:
  - data/raw/weather/hubs_weather_historical.parquet
  - data/raw/weather/hubs_weather_forecast_latest.parquet
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

OUT_DIR = Path("data/raw/weather")
HIST_PATH = OUT_DIR / "hubs_weather_historical.parquet"
LIVE_PATH = OUT_DIR / "hubs_weather_forecast_latest.parquet"

HUB_STATIONS: dict[str, tuple[float, float]] = {
    "chicago": (41.8781, -87.6298),
    "indy": (39.7684, -86.1581),
    "nola": (29.9511, -90.0715),
}
HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_speed_100m,wind_gusts_10m"
logger = logging.getLogger(__name__)


def _fetch_station(name: str, lat: float, lon: float, start: str | None = None, end: str | None = None, forecast_days: int | None = None) -> pd.DataFrame:
    if forecast_days is not None:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {"latitude": lat, "longitude": lon, "hourly": HOURLY_VARS, "forecast_days": forecast_days, "timezone": "UTC"}
    else:
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        params = {"latitude": lat, "longitude": lon, "hourly": HOURLY_VARS, "start_date": start, "end_date": end, "timezone": "UTC"}
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            h = r.json()["hourly"]
            break
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            if attempt == 3:
                raise
            wait = 5 * attempt
            logger.warning("Open-Meteo %s attempt %d failed (%s); retrying in %ds", name, attempt, exc, wait)
            time.sleep(wait)
    else:
        assert last_err is not None
        raise last_err
    df = pd.DataFrame({
        "interval_start": pd.to_datetime(h["time"], utc=True),
        f"{name}_temp_c": h["temperature_2m"],
        f"{name}_rh": h["relative_humidity_2m"],
        f"{name}_ws10": h["wind_speed_10m"],
        f"{name}_ws100": h["wind_speed_100m"],
        f"{name}_gust10": h["wind_gusts_10m"],
    })
    return df


def fetch_historical(start: date, end: date) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged: pd.DataFrame | None = None
    for name, (lat, lon) in HUB_STATIONS.items():
        logger.info("Fetching historical weather for %s (%s -> %s)...", name, start, end)
        part = _fetch_station(name, lat, lon, start=start.isoformat(), end=end.isoformat())
        merged = part if merged is None else merged.merge(part, on="interval_start", how="outer")
    assert merged is not None
    if HIST_PATH.exists():
        old = pd.read_parquet(HIST_PATH)
        old["interval_start"] = pd.to_datetime(old["interval_start"], utc=True)
        merged = pd.concat([old, merged], ignore_index=True).drop_duplicates("interval_start", keep="last")
    merged = merged.sort_values("interval_start").reset_index(drop=True)
    merged.to_parquet(HIST_PATH, index=False)
    logger.info("Saved %d rows -> %s", len(merged), HIST_PATH)
    return HIST_PATH


def fetch_live(forecast_days: int = 3) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged: pd.DataFrame | None = None
    for name, (lat, lon) in HUB_STATIONS.items():
        part = _fetch_station(name, lat, lon, forecast_days=forecast_days)
        merged = part if merged is None else merged.merge(part, on="interval_start", how="outer")
    assert merged is not None
    merged = merged.sort_values("interval_start").reset_index(drop=True)
    merged.to_parquet(LIVE_PATH, index=False)
    logger.info("Saved %d live forecast rows -> %s", len(merged), LIVE_PATH)
    return LIVE_PATH


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("historical", "live", "both"), default="both")
    p.add_argument("--start", type=date.fromisoformat, default=date(2024, 12, 23))
    p.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    p.add_argument("--forecast-days", type=int, default=3)
    args = p.parse_args()
    if args.mode in ("historical", "both"):
        fetch_historical(args.start, args.end)
    if args.mode in ("live", "both"):
        fetch_live(args.forecast_days)


if __name__ == "__main__":
    main()
