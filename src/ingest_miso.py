"""Ingest MISO market data for MINN.HUB.

Fast parallel path:
  - DA/RT hourly LMP CSVs are downloaded directly from docs.misoenergy.org with
    HTTP keep-alive and filtered to target nodes before pivoting (avoids
    melting/pivoting all ~2,600 nodes per day inside gridstatus).
  - MISO market hours-ending (HE 1..24) are fixed Eastern Standard Time (EST,
    UTC-5 year-round, no DST shift).
  - Load forecasts (MTLF) are fetched via gridstatus.MISO().get_load_forecast
    using a thread pool.

Guardrails:
  - Negative LMPs are preserved verbatim (never clipped or log-transformed).
  - All timestamp columns are converted to timezone-aware UTC to avoid DST bugs.

Usage:
  python src/ingest_miso.py --start 2024-12-23 --end 2026-12-21 --datasets da rt load_forecast
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import certifi
import gridstatus
import pandas as pd
import requests

# Ensure stdlib urllib (used internally by pandas/gridstatus) uses certifi CA bundle
# on macOS Python installs that do not link system root certificates.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

MISO_REPORT_BASE = "https://docs.misoenergy.org/marketreports"
DEFAULT_OUT_DIR = Path("data/raw/miso")
DEFAULT_LOCATIONS = ["MINN.HUB"]
TIMESTAMP_COLS = ("Time", "Interval Start", "Interval End", "Publish Time")
EST = timezone(timedelta(hours=-5))  # MISO market reports use fixed EST (UTC-5)

logger = logging.getLogger(__name__)
_thread_local = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _thread_local.session = sess
    return sess


def _normalize_timestamps_utc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in TIMESTAMP_COLS:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
    return out


def _iter_dates(start: date, end: date) -> list[date]:
    if end < start:
        raise ValueError(f"end date {end} is before start date {start}")
    days: list[date] = []
    cur = start
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def _existing_miso_dates(path: Path, date_col: str = "Interval Start") -> set[date]:
    """Return market operating dates (fixed EST) already stored in Parquet."""
    if not path.exists():
        return set()
    df = pd.read_parquet(path, columns=[date_col])
    if df.empty:
        return set()
    if date_col == "File Date":
        return {date.fromisoformat(str(x)) for x in df[date_col].dropna().unique()}
    est_series = pd.to_datetime(df[date_col], utc=True).dt.tz_convert(EST)
    counts = est_series.dt.date.value_counts()
    # Treat a date as complete only if it has all 24 hours.
    return {d for d, cnt in counts.items() if cnt >= 24}


def _fetch_text_with_retry(url: str, label: str, max_retries: int = 3, backoff: float = 1.5) -> str | None:
    session = _get_session()
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            time.sleep(backoff * (2 ** (attempt - 1)))
    logger.warning("%s failed after %d attempts: %s", label, max_retries, last_exc)
    return None


def _parse_hourly_lmp_csv(
    text: str,
    target_date: date,
    market: str,
    locations: set[str],
    settlement_status: str | None = None,
) -> list[dict]:
    """Parse MISO DA/RT hourly LMP CSV filtering to target nodes before pivoting."""
    lines = text.splitlines()
    header_idx: int | None = None
    for i, line in enumerate(lines[:15]):
        if line.startswith("Node,Type,Value,"):
            header_idx = i
            break
    if header_idx is None:
        return []

    header = next(csv.reader([lines[header_idx]]))
    he_cols = [(idx, col.strip()) for idx, col in enumerate(header) if col.strip().startswith("HE ")]
    if not he_cols:
        return []

    prefixes = tuple(f"{loc}," for loc in locations)
    # node -> {type, values: {LMP/MCC/MLC: {he_int: float}}}
    grouped: dict[str, dict] = {}
    for line in lines[header_idx + 1 :]:
        if not line.startswith(prefixes):
            continue
        row = next(csv.reader([line]))
        if len(row) < 4:
            continue
        node = row[0].strip()
        loc_type = row[1].strip()
        metric = row[2].strip()
        if metric not in ("LMP", "MCC", "MLC"):
            continue
        entry = grouped.setdefault(node, {"type": loc_type, "values": {}})
        m_dict = entry["values"].setdefault(metric, {})
        for idx, col in he_cols:
            if idx >= len(row) or row[idx].strip() == "":
                continue
            he_num = int(col.split()[1])
            m_dict[he_num] = float(row[idx])

    records: list[dict] = []
    for node, entry in grouped.items():
        lmp_vals = entry["values"].get("LMP", {})
        mcc_vals = entry["values"].get("MCC", {})
        mlc_vals = entry["values"].get("MLC", {})
        for he_num in sorted(lmp_vals):
            start_est = datetime(target_date.year, target_date.month, target_date.day, he_num - 1, 0, tzinfo=EST)
            end_est = start_est + timedelta(hours=1)
            lmp = lmp_vals[he_num]
            mcc = mcc_vals.get(he_num, 0.0)
            mlc = mlc_vals.get(he_num, 0.0)
            mec = round(lmp - mcc - mlc, 6)
            rec = {
                "Time": start_est.astimezone(timezone.utc),
                "Interval Start": start_est.astimezone(timezone.utc),
                "Interval End": end_est.astimezone(timezone.utc),
                "Market": market,
                "Location": node,
                "Location Type": entry["type"],
                "LMP": lmp,
                "Energy": mec,
                "Congestion": mcc,
                "Loss": mlc,
            }
            if settlement_status is not None:
                rec["Settlement Status"] = settlement_status
            records.append(rec)
    return records


def _fetch_one_da_day(d: date, locations: set[str]) -> list[dict]:
    stamp = d.strftime("%Y%m%d")
    url = f"{MISO_REPORT_BASE}/{stamp}_da_expost_lmp.csv"
    text = _fetch_text_with_retry(url, label=f"DA LMP {d.isoformat()}")
    if not text:
        return []
    return _parse_hourly_lmp_csv(text, d, "DAY_AHEAD_HOURLY", locations)


def _fetch_one_rt_day(d: date, locations: set[str], allow_prelim_fallback: bool = True) -> list[dict]:
    stamp = d.strftime("%Y%m%d")
    url_final = f"{MISO_REPORT_BASE}/{stamp}_rt_lmp_final.csv"
    text = _fetch_text_with_retry(url_final, label=f"RT final LMP {d.isoformat()}", max_retries=2)
    if text:
        return _parse_hourly_lmp_csv(text, d, "REAL_TIME_HOURLY_FINAL", locations, settlement_status="final")
    if allow_prelim_fallback:
        url_prelim = f"{MISO_REPORT_BASE}/{stamp}_rt_lmp_prelim.csv"
        text = _fetch_text_with_retry(url_prelim, label=f"RT prelim LMP {d.isoformat()}", max_retries=2)
        if text:
            return _parse_hourly_lmp_csv(text, d, "REAL_TIME_HOURLY_PRELIM", locations, settlement_status="prelim")
    return []


def _fetch_one_load_forecast(d: date) -> pd.DataFrame | None:
    d_str = d.isoformat()
    miso = getattr(_thread_local, "miso", None)
    if miso is None:
        miso = gridstatus.MISO()
        _thread_local.miso = miso
    for attempt in range(1, 3):
        try:
            df = miso.get_load_forecast(date=d_str)
            if df is None or df.empty:
                return None
            df = df.copy()
            df["File Date"] = d_str
            return _normalize_timestamps_utc(df)
        except Exception as exc:
            msg = str(exc)
            if "404" in msg or "Not Found" in msg or "no data" in msg.lower():
                return None
            if attempt == 2:
                logger.warning("Load forecast %s failed: %s", d_str, exc)
                return None
            time.sleep(1.5)
    return None


def _run_parallel_records(
    dates: list[date],
    worker: Callable[[date], list[dict]],
    workers: int,
    label: str,
) -> pd.DataFrame:
    if not dates:
        return pd.DataFrame()
    all_records: list[dict] = []
    missing = 0
    done = 0
    total = len(dates)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(worker, d): d for d in dates}
        for fut in as_completed(futures):
            done += 1
            recs = fut.result()
            if recs:
                all_records.extend(recs)
            else:
                missing += 1
            if done % 100 == 0 or done == total:
                elapsed = time.monotonic() - t0
                logger.info("%s progress: %d/%d days (missing=%d, %.1fs)", label, done, total, missing, elapsed)
    if not all_records:
        return pd.DataFrame()
    return _normalize_timestamps_utc(pd.DataFrame(all_records))


def _run_parallel_frames(
    dates: list[date],
    worker: Callable[[date], pd.DataFrame | None],
    workers: int,
    label: str,
) -> pd.DataFrame:
    if not dates:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    missing = 0
    done = 0
    total = len(dates)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(worker, d): d for d in dates}
        for fut in as_completed(futures):
            done += 1
            df = fut.result()
            if df is not None and not df.empty:
                frames.append(df)
            else:
                missing += 1
            if done % 100 == 0 or done == total:
                elapsed = time.monotonic() - t0
                logger.info("%s progress: %d/%d days (missing=%d, %.1fs)", label, done, total, missing, elapsed)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _merge_and_save_parquet(
    new_df: pd.DataFrame,
    out_path: Path,
    dedupe_cols: list[str],
    overwrite: bool = False,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and out_path.exists():
        out_path.unlink()

    if out_path.exists():
        existing = pd.read_parquet(out_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    valid_dedupe = [c for c in dedupe_cols if c in combined.columns]
    if valid_dedupe:
        combined = combined.drop_duplicates(subset=valid_dedupe, keep="last")
        combined = combined.sort_values(valid_dedupe).reset_index(drop=True)
    combined.to_parquet(out_path, index=False)
    return combined


def parse_args() -> argparse.Namespace:
    default_end = date.today() - timedelta(days=2)
    default_start = default_end - timedelta(days=7)

    parser = argparse.ArgumentParser(description="Ingest MISO LMP and load forecast data.")
    parser.add_argument("--start", type=date.fromisoformat, default=default_start, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=date.fromisoformat, default=default_end, help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--locations",
        nargs="+",
        default=DEFAULT_LOCATIONS,
        help="MISO hub/node names to retain (default: MINN.HUB).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("da", "rt", "rt5m", "load_forecast"),
        default=["da", "rt", "load_forecast"],
        help="Which datasets to ingest.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download threads (default: 8).")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip dates already present with complete rows in the output Parquet file.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for raw MISO Parquet files.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Parquet files instead of merging.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    all_dates = _iter_dates(args.start, args.end)
    loc_set = set(args.locations)

    if "da" in args.datasets:
        path = args.out_dir / "da_hourly_lmp.parquet"
        existing = _existing_miso_dates(path) if (args.skip_existing and not args.overwrite) else set()
        dates = [d for d in all_dates if d not in existing]
        logger.info("DA hourly LMP: fetching %d days (skipped %d existing) with %d workers", len(dates), len(all_dates) - len(dates), args.workers)
        da_df = _run_parallel_records(dates, lambda d: _fetch_one_da_day(d, loc_set), args.workers, "DA LMP")
        if not da_df.empty:
            merged = _merge_and_save_parquet(da_df, path, ["Interval Start", "Location", "Market"], overwrite=args.overwrite)
            logger.info("Saved DA hourly LMP: %s | rows=%d | %s -> %s", path, len(merged), merged["Interval Start"].min(), merged["Interval Start"].max())
        elif not dates:
            logger.info("DA hourly LMP: all requested dates already present.")
        else:
            logger.warning("No DA hourly LMP rows collected for %s -> %s", args.start, args.end)

    if "rt" in args.datasets:
        path = args.out_dir / "rt_hourly_lmp.parquet"
        existing = _existing_miso_dates(path) if (args.skip_existing and not args.overwrite) else set()
        dates = [d for d in all_dates if d not in existing]
        logger.info("RT hourly LMP: fetching %d days (skipped %d existing) with %d workers", len(dates), len(all_dates) - len(dates), args.workers)
        rt_df = _run_parallel_records(dates, lambda d: _fetch_one_rt_day(d, loc_set), args.workers, "RT LMP")
        if not rt_df.empty:
            rt_df = rt_df.copy()
            status_rank = {"prelim": 0, "final": 1}
            rt_df["_rank"] = rt_df["Settlement Status"].map(status_rank).fillna(0)
            rt_df = rt_df.sort_values(["Interval Start", "Location", "_rank"])
            merged = _merge_and_save_parquet(rt_df, path, ["Interval Start", "Location"], overwrite=args.overwrite)
            if "_rank" in merged.columns:
                merged = merged.drop(columns=["_rank"])
                merged.to_parquet(path, index=False)
            logger.info("Saved RT hourly LMP: %s | rows=%d | %s -> %s", path, len(merged), merged["Interval Start"].min(), merged["Interval Start"].max())
        elif not dates:
            logger.info("RT hourly LMP: all requested dates already present.")
        else:
            logger.warning("No RT hourly LMP rows collected for %s -> %s", args.start, args.end)

    if "rt5m" in args.datasets:
        miso = gridstatus.MISO()
        frames: list[pd.DataFrame] = []
        cur = args.start
        while cur <= args.end:
            chunk_end = min(cur + timedelta(days=6), args.end)
            logger.info("Fetching RT 5-min final LMP | %s -> %s", cur.isoformat(), chunk_end.isoformat())
            try:
                df = miso.get_lmp_real_time_5_min_final(date=cur.isoformat(), end=chunk_end.isoformat())
                if df is not None and not df.empty and "Location" in df.columns:
                    sub = df[df["Location"].isin(loc_set)].copy()
                    if not sub.empty:
                        frames.append(_normalize_timestamps_utc(sub))
            except Exception as exc:
                logger.warning("RT 5-min %s->%s failed: %s", cur, chunk_end, exc)
            cur = chunk_end + timedelta(days=1)
        if frames:
            path = args.out_dir / "rt_5min_lmp.parquet"
            merged = _merge_and_save_parquet(pd.concat(frames, ignore_index=True), path, ["Interval Start", "Location", "Market"], overwrite=args.overwrite)
            logger.info("Saved RT 5-min LMP: %s | rows=%d", path, len(merged))

    if "load_forecast" in args.datasets:
        path = args.out_dir / "load_forecast.parquet"
        existing = _existing_miso_dates(path, date_col="File Date") if (args.skip_existing and not args.overwrite) else set()
        dates = [d for d in all_dates if d not in existing]
        logger.info("Load forecast (MTLF): fetching %d days (skipped %d existing) with %d workers", len(dates), len(all_dates) - len(dates), args.workers)
        lf_df = _run_parallel_frames(dates, _fetch_one_load_forecast, args.workers, "Load Forecast")
        if not lf_df.empty:
            dedupe = ["File Date", "Interval Start"] if "Interval Start" in lf_df.columns else ["File Date", "Time"]
            merged = _merge_and_save_parquet(lf_df, path, dedupe, overwrite=args.overwrite)
            logger.info("Saved load forecast: %s | rows=%d | cols=%s", path, len(merged), list(merged.columns))
        elif not dates:
            logger.info("Load forecast: all requested dates already present.")
        else:
            logger.warning("No load forecast rows collected for %s -> %s", args.start, args.end)


if __name__ == "__main__":
    main()
