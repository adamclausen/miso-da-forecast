"""Ingest v3 challenger extras: MISO wind forecast & FRED Henry Hub gas.

Datasets saved:
  - data/raw/miso/wind_forecast.parquet  (MISO MOM report: North, Central, South, MISO MW)
  - data/raw/gas/henry_hub.parquet       (FRED DHHNGSP daily spot price, $/MMBtu)

Both sources are free and require no API key.

Usage:
  python src/ingest_extras.py --start 2024-12-23 --end 2026-12-23 --workers 8 --skip-existing
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import certifi
import gridstatus
import pandas as pd
import requests

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

WIND_OUT_PATH = Path("data/raw/miso/wind_forecast.parquet")
SOLAR_OUT_PATH = Path("data/raw/miso/solar_forecast.parquet")
OUTAGE_OUT_PATH = Path("data/raw/miso/outages_forecast.parquet")
GAS_OUT_PATH = Path("data/raw/gas/henry_hub.parquet")
FRED_GAS_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP"

logger = logging.getLogger(__name__)
_thread_local = threading.local()


def fetch_henry_hub(start: date, out_path: Path = GAS_OUT_PATH) -> pd.DataFrame:
    resp = requests.get(FRED_GAS_URL, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = ["gas_date", "hh_price"]
    df["gas_date"] = pd.to_datetime(df["gas_date"], errors="coerce").dt.date
    df["hh_price"] = pd.to_numeric(df["hh_price"], errors="coerce")
    df = df.dropna(subset=["gas_date", "hh_price"])
    df = df[df["gas_date"] >= (start - timedelta(days=30))].sort_values("gas_date").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        existing["gas_date"] = pd.to_datetime(existing["gas_date"]).dt.date
        df = pd.concat([existing, df], ignore_index=True).drop_duplicates(subset=["gas_date"], keep="last").sort_values("gas_date").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved Henry Hub gas: %s | rows=%d | %s -> %s", out_path, len(df), df["gas_date"].min(), df["gas_date"].max())
    return df


def _existing_file_dates(path: Path) -> set[date]:
    if not path.exists():
        return set()
    df = pd.read_parquet(path, columns=["File Date"])
    return {date.fromisoformat(str(x)) for x in df["File Date"].dropna().unique()}


def _fetch_one_wind(d: date) -> pd.DataFrame | None:
    d_str = d.isoformat()
    miso = getattr(_thread_local, "miso", None)
    if miso is None:
        miso = gridstatus.MISO()
        _thread_local.miso = miso
    for attempt in range(1, 3):
        try:
            wf = miso.get_wind_forecast(date=d_str)
            if wf is None or wf.empty:
                return None
            wf = wf.copy()
            for col in ("Interval Start", "Interval End", "Publish Time"):
                if col in wf.columns:
                    wf[col] = pd.to_datetime(wf[col], utc=True, errors="coerce")
            wf["File Date"] = d_str
            return wf
        except Exception as exc:
            msg = str(exc)
            if "404" in msg or "Not Found" in msg:
                return None
            if attempt == 2:
                logger.warning("Wind forecast %s failed: %s", d_str, exc)
                return None
            time.sleep(1.5)
    return None


def fetch_wind_forecasts(
    start: date,
    end: date,
    workers: int = 8,
    skip_existing: bool = True,
    out_path: Path = WIND_OUT_PATH,
) -> pd.DataFrame:
    all_dates: list[date] = []
    cur = start
    while cur <= end:
        all_dates.append(cur)
        cur += timedelta(days=1)

    existing = _existing_file_dates(out_path) if skip_existing else set()
    dates = [d for d in all_dates if d not in existing]
    logger.info("MISO wind forecast: fetching %d days (skipped %d existing) with %d workers", len(dates), len(all_dates) - len(dates), workers)

    frames: list[pd.DataFrame] = []
    missing = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_one_wind, d) for d in dates]
        for done, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)
            else:
                missing += 1
            if done % 100 == 0 or done == len(dates):
                logger.info("Wind forecast progress: %d/%d (missing=%d, %.1fs)", done, len(dates), missing, time.monotonic() - t0)

    if frames:
        new_df = pd.concat(frames, ignore_index=True)
        if out_path.exists():
            combined = pd.concat([pd.read_parquet(out_path), new_df], ignore_index=True)
        else:
            combined = new_df
        combined = combined.drop_duplicates(subset=["File Date", "Interval Start"], keep="last")
        combined = combined.sort_values(["File Date", "Interval Start"]).reset_index(drop=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out_path, index=False)
        logger.info("Saved MISO wind forecast: %s | rows=%d | file_dates=%d", out_path, len(combined), combined["File Date"].nunique())
        return combined
    return pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()


def _fetch_one_mom_extra(d: date, kind: str) -> pd.DataFrame | None:
    d_str = d.isoformat()
    miso = getattr(_thread_local, "miso", None)
    if miso is None:
        miso = gridstatus.MISO()
        _thread_local.miso = miso
    fn = miso.get_solar_forecast if kind == "solar" else miso.get_generation_outages_forecast
    for attempt in range(1, 3):
        try:
            df = fn(date=d_str)
            if df is None or df.empty:
                return None
            df = df.copy()
            for col in ("Interval Start", "Interval End", "Publish Time"):
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
            df["File Date"] = d_str
            return df
        except Exception as exc:
            if "404" in str(exc) or "Not Found" in str(exc):
                return None
            if attempt == 2:
                logger.warning("%s forecast %s failed: %s", kind, d_str, exc)
                return None
            time.sleep(1.5)
    return None


def fetch_mom_extra(
    kind: str,
    out_path: Path,
    dedupe_cols: list[str],
    start: date,
    end: date,
    workers: int = 8,
    skip_existing: bool = True,
) -> pd.DataFrame:
    all_dates: list[date] = []
    cur = start
    while cur <= end:
        all_dates.append(cur)
        cur += timedelta(days=1)

    existing = _existing_file_dates(out_path) if skip_existing else set()
    dates = [d for d in all_dates if d not in existing]
    logger.info("MISO %s forecast: fetching %d days (skipped %d existing) with %d workers", kind, len(dates), len(all_dates) - len(dates), workers)
    frames: list[pd.DataFrame] = []
    if dates:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_one_mom_extra, d, kind) for d in dates]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None and not res.empty:
                    frames.append(res)
    if frames:
        new_df = pd.concat(frames, ignore_index=True)
        combined = pd.concat([pd.read_parquet(out_path), new_df], ignore_index=True) if out_path.exists() else new_df
        combined = combined.drop_duplicates(subset=dedupe_cols, keep="last").sort_values(dedupe_cols).reset_index(drop=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out_path, index=False)
        logger.info("Saved MISO %s forecast: %s | rows=%d", kind, out_path, len(combined))
        return combined
    return pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Ingest MISO wind/solar/outage forecasts & FRED Henry Hub gas prices.")
    parser.add_argument("--start", type=date.fromisoformat, default=date.today() - timedelta(days=365 * 2))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    fetch_henry_hub(args.start)
    fetch_wind_forecasts(args.start, args.end, workers=args.workers, skip_existing=args.skip_existing)
    fetch_mom_extra("solar", SOLAR_OUT_PATH, ["File Date", "Interval Start"], args.start, args.end, workers=args.workers, skip_existing=args.skip_existing)
    fetch_mom_extra("outages", OUTAGE_OUT_PATH, ["File Date", "Interval Start", "Region"], args.start, args.end, workers=args.workers, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
