"""Ingest Open-Meteo historical forecast and live forecast weather data.

Stations:
  - Load signal (Twin Cities): KMSP (Minneapolis-St. Paul International Airport)
  - Wind supply & congestion corridor: Fargo ND, Sioux Falls SD,
    Worthington MN, Mason City IA

All timestamps are explicitly stored as timezone-aware UTC (`time`) to avoid
DST ambiguities. Convert to `America/Chicago` downstream when aligning to MISO
operating hours and the D-1 9:30 AM CT bid cutoff.

Usage:
  python src/ingest_weather.py --mode historical --start 2024-01-01 --end 2024-12-31
  python src/ingest_weather.py --mode live --forecast-days 3
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LIVE_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_OUT_DIR = Path("data/raw/weather")

HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_10m",
    "wind_speed_80m",
    "wind_speed_100m",
    "wind_gusts_10m",
]


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    role: str
    latitude: float
    longitude: float


STATIONS: tuple[Station, ...] = (
    Station("msp", "Minneapolis-St. Paul (KMSP)", "load", 44.8848, -93.2223),
    Station("fargo", "Fargo, ND", "wind_corridor", 46.9207, -96.8158),
    Station("sioux_falls", "Sioux Falls, SD", "wind_corridor", 43.5820, -96.7419),
    Station("worthington", "Worthington, MN", "wind_corridor", 43.6550, -95.5792),
    Station("mason_city", "Mason City, IA", "wind_corridor", 43.1578, -93.3312),
)

logger = logging.getLogger(__name__)


def _date_chunks(start: date, end: date, chunk_days: int) -> Iterable[tuple[date, date]]:
    if end < start:
        raise ValueError(f"end date {end} is before start date {start}")
    cur = start
    step = timedelta(days=chunk_days - 1)
    while cur <= end:
        chunk_end = min(cur + step, end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def _request_json(
    session: requests.Session,
    url: str,
    params: dict[str, object],
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, params=params, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"Transient HTTP {resp.status_code}: {resp.text[:200]}",
                    response=resp,
                )
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            if attempt == max_retries:
                break
            sleep_for = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Request failed (attempt %d/%d): %s. Retrying in %.1fs...",
                attempt,
                max_retries,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
    raise RuntimeError(f"Failed Open-Meteo request after {max_retries} attempts: {last_err}")


def _payload_to_df(payload: dict, station: Station, source: str, fetched_at: datetime) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError(f"Missing 'hourly.time' in response for station {station.station_id}")

    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.insert(0, "station", station.station_id)
    df.insert(1, "role", station.role)
    df["latitude"] = float(payload.get("latitude", station.latitude))
    df["longitude"] = float(payload.get("longitude", station.longitude))
    df["source"] = source
    df["fetched_at"] = pd.Timestamp(fetched_at).tz_convert("UTC") if fetched_at.tzinfo else pd.Timestamp(fetched_at, tz="UTC")
    return df


def fetch_historical_station(
    session: requests.Session,
    station: Station,
    start: date,
    end: date,
    chunk_days: int = 90,
) -> pd.DataFrame:
    fetched_at = datetime.now(timezone.utc)
    frames: list[pd.DataFrame] = []
    for c_start, c_end in _date_chunks(start, end, chunk_days):
        logger.info(
            "Fetching historical forecast | station=%s | %s -> %s",
            station.station_id,
            c_start.isoformat(),
            c_end.isoformat(),
        )
        params: dict[str, object] = {
            "latitude": station.latitude,
            "longitude": station.longitude,
            "start_date": c_start.isoformat(),
            "end_date": c_end.isoformat(),
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "UTC",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
        }
        payload = _request_json(session, HISTORICAL_FORECAST_URL, params)
        frames.append(_payload_to_df(payload, station, "historical_forecast", fetched_at))
        time.sleep(0.25)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["station", "time"], keep="last")
    combined = combined.sort_values(["station", "time"]).reset_index(drop=True)
    return combined


def fetch_live_station(
    session: requests.Session,
    station: Station,
    forecast_days: int = 3,
    past_days: int = 1,
) -> pd.DataFrame:
    fetched_at = datetime.now(timezone.utc)
    logger.info(
        "Fetching live forecast | station=%s | past_days=%d forecast_days=%d",
        station.station_id,
        past_days,
        forecast_days,
    )
    params: dict[str, object] = {
        "latitude": station.latitude,
        "longitude": station.longitude,
        "past_days": past_days,
        "forecast_days": forecast_days,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
    }
    payload = _request_json(session, LIVE_FORECAST_URL, params)
    df = _payload_to_df(payload, station, "live_forecast", fetched_at)
    return df.sort_values(["station", "time"]).reset_index(drop=True)


def _merge_and_save_parquet(new_df: pd.DataFrame, out_path: Path, dedupe_cols: list[str]) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.drop_duplicates(subset=dedupe_cols, keep="last")
    combined = combined.sort_values(dedupe_cols).reset_index(drop=True)
    combined.to_parquet(out_path, index=False)
    return combined


def parse_args() -> argparse.Namespace:
    default_end = date.today() - timedelta(days=1)
    default_start = default_end - timedelta(days=365 * 2)

    parser = argparse.ArgumentParser(description="Ingest Open-Meteo weather data for MISO DA forecasting.")
    parser.add_argument(
        "--mode",
        choices=("historical", "live", "both"),
        default="historical",
        help="Whether to fetch historical forecast archive, live forecast, or both.",
    )
    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=default_start,
        help="Historical start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=default_end,
        help="Historical end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=90,
        help="Days per historical API request.",
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=3,
        help="Days ahead to pull in live forecast mode.",
    )
    parser.add_argument(
        "--past-days",
        type=int,
        default=1,
        help="Past days to include in live forecast mode.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for raw weather Parquet files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing historical Parquet instead of merging.",
    )
    parser.add_argument(
        "--stations",
        nargs="*",
        choices=[s.station_id for s in STATIONS],
        help="Optional subset of station IDs to fetch.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    selected = tuple(
        s for s in STATIONS if not args.stations or s.station_id in args.stations
    )

    with requests.Session() as session:
        if args.mode in ("historical", "both"):
            frames = [
                fetch_historical_station(session, s, args.start, args.end, chunk_days=args.chunk_days)
                for s in selected
            ]
            hist_df = pd.concat(frames, ignore_index=True)
            hist_path = args.out_dir / "weather_historical.parquet"
            if args.overwrite and hist_path.exists():
                hist_path.unlink()
            merged = _merge_and_save_parquet(hist_df, hist_path, ["station", "time"])
            logger.info(
                "Saved historical weather: %s | rows=%d | stations=%d | %s -> %s",
                hist_path,
                len(merged),
                merged["station"].nunique(),
                merged["time"].min(),
                merged["time"].max(),
            )

        if args.mode in ("live", "both"):
            frames = [
                fetch_live_station(
                    session,
                    s,
                    forecast_days=args.forecast_days,
                    past_days=args.past_days,
                )
                for s in selected
            ]
            live_df = pd.concat(frames, ignore_index=True)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            latest_path = args.out_dir / "weather_forecast_latest.parquet"
            live_df.to_parquet(latest_path, index=False)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%MZ")
            snap_dir = args.out_dir / "forecasts"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_path = snap_dir / f"forecast_{stamp}.parquet"
            live_df.to_parquet(snap_path, index=False)

            logger.info(
                "Saved live forecast: %s (snapshot: %s) | rows=%d | %s -> %s",
                latest_path,
                snap_path,
                len(live_df),
                live_df["time"].min(),
                live_df["time"].max(),
            )


if __name__ == "__main__":
    main()
