"""Generate tomorrow's 24-hour MINN.HUB Day-Ahead LMP forecast curve.

Uses the trained Phase 3 residual quantile models (`comp_resid` as primary
probabilistic curve, plus `direct_resid` alongside it) and logs every forecast
to `reports/daily_forecasts/` and `reports/daily_forecast_log.parquet` with an
explicit `before_cutoff` flag (`issued_at_utc <= D-1 09:30 America/Chicago`).

Usage:
  # Replay / dry-run from local cached raw data:
  python src/predict_daily.py --target-date 2026-12-20 --offline

  # Live run for tomorrow (fetches latest Open-Meteo live forecast & recent MISO data):
  python src/predict_daily.py
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import (
    CT_TZ,
    EST_TZ,
    RAW_DA_PATH,
    RAW_LF_PATH,
    RAW_RT_PATH,
    RAW_WX_PATH,
    _add_calendar_features,
    _add_lag_and_rolling_features,
    _align_load_forecast,
    _compute_cutoff_utc,
    _pivot_weather,
)

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
LIVE_WX_PATH = Path("data/raw/weather/weather_forecast_latest.parquet")

COMPONENTS = ("da_energy", "da_congestion", "da_loss")
QUANTILES = (10, 50, 90)

logger = logging.getLogger(__name__)


def _load_models(models_dir: Path) -> tuple[list[str], dict, dict, dict]:
    feat_cols = json.loads((models_dir / "feature_cols.json").read_text())
    direct_resid = {
        f"p{q}": joblib.load(models_dir / f"model_direct_resid_p{q}.joblib")
        for q in QUANTILES
    }
    comp_resid = {
        comp: {
            f"p{q}": joblib.load(models_dir / f"model_{comp}_resid_p{q}.joblib")
            for q in QUANTILES
        }
        for comp in COMPONENTS
    }
    spread_models = {}
    if (models_dir / "spread_p50.joblib").exists():
        spread_models = {
            "p10": joblib.load(models_dir / "spread_p10.joblib"),
            "p50": joblib.load(models_dir / "spread_p50.joblib"),
            "p90": joblib.load(models_dir / "spread_p90.joblib"),
            "spike_clf": joblib.load(models_dir / "spread_spike_clf.joblib"),
        }
    return feat_cols, direct_resid, comp_resid, spread_models


def _build_target_features(
    target_date: date,
    da_path: Path = RAW_DA_PATH,
    rt_path: Path = RAW_RT_PATH,
    lf_path: Path = RAW_LF_PATH,
    wx_path: Path = RAW_WX_PATH,
    live_wx_path: Path | None = LIVE_WX_PATH,
) -> pd.DataFrame:
    """Build leak-free features for the 24 hours of operating day `target_date`."""
    # Target hourly grid in fixed EST (HE 1..24)
    est_start = pd.Timestamp(year=target_date.year, month=target_date.month, day=target_date.day, hour=0, tz=EST_TZ)
    target_hours_utc = pd.date_range(est_start, periods=24, freq="h").tz_convert("UTC")

    # History window for lags/rolling (14 days prior covers 168h + rolling safely)
    hist_start = target_hours_utc.min() - pd.Timedelta(days=14)

    da = pd.read_parquet(da_path)
    da["Interval Start"] = pd.to_datetime(da["Interval Start"], utc=True)
    da = da.rename(
        columns={
            "Interval Start": "interval_start",
            "Interval End": "interval_end",
            "Location": "location",
            "LMP": "da_lmp",
            "Energy": "da_energy",
            "Congestion": "da_congestion",
            "Loss": "da_loss",
        }
    )
    da = da[da["interval_start"].between(hist_start, target_hours_utc.min() - pd.Timedelta(hours=1))]
    da = da[["interval_start", "location", "da_lmp", "da_energy", "da_congestion", "da_loss"]].copy()

    # Placeholder rows for target_date (actual prices strictly absent!)
    target_df = pd.DataFrame(
        {
            "interval_start": target_hours_utc,
            "location": "MINN.HUB",
            "da_lmp": np.nan,
            "da_energy": np.nan,
            "da_congestion": np.nan,
            "da_loss": np.nan,
        }
    )
    combined = pd.concat([da, target_df], ignore_index=True)
    combined = combined.sort_values("interval_start").drop_duplicates(subset=["interval_start"], keep="last").reset_index(drop=True)
    combined["operating_date"] = combined["interval_start"].dt.tz_convert(EST_TZ).dt.date
    combined["cutoff_utc"] = _compute_cutoff_utc(combined["operating_date"])

    # RT history (strictly before target_date; shifted >=48h in _add_lag_and_rolling_features)
    rt = pd.read_parquet(rt_path)
    rt["Interval Start"] = pd.to_datetime(rt["Interval Start"], utc=True)
    rt = rt.rename(columns={"Interval Start": "interval_start", "LMP": "rt_lmp"})
    rt = rt[rt["interval_start"] < target_hours_utc.min()][["interval_start", "rt_lmp"]].drop_duplicates("interval_start", keep="last")
    combined = combined.merge(rt, on="interval_start", how="left")
    combined["da_rt_spread"] = combined["da_lmp"] - combined["rt_lmp"]

    # Leak-free load forecast aligned to D-1 09:30 CT cutoff
    lf = pd.read_parquet(lf_path)
    lf_aligned = _align_load_forecast(combined, lf)
    combined = combined.merge(lf_aligned, on="interval_start", how="left")

    # Weather: historical + optional live forecast overlay for future hours
    wx_parts = [pd.read_parquet(wx_path)]
    if live_wx_path is not None and live_wx_path.exists():
        wx_parts.append(pd.read_parquet(live_wx_path))
    wx_all = pd.concat(wx_parts, ignore_index=True)
    wx_wide = _pivot_weather(wx_all)
    combined = combined.merge(wx_wide, on="interval_start", how="left")

    combined = _add_calendar_features(combined)
    combined = _add_lag_and_rolling_features(combined)

    out = combined[combined["operating_date"] == target_date].sort_values("interval_start").reset_index(drop=True)
    return out


def predict_day(
    target_date: date,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    offline: bool = False,
) -> pd.DataFrame:
    if not offline:
        # Attempt fresh weather + recent MISO pulls using existing ingestion scripts
        import subprocess
        import sys

        d_m2 = (target_date - timedelta(days=2)).isoformat()
        d_m1 = (target_date - timedelta(days=1)).isoformat()
        logger.info("Refreshing live weather forecast and recent MISO data (%s -> %s)...", d_m2, d_m1)
        subprocess.run(
            [sys.executable, "src/ingest_weather.py", "--mode", "live", "--forecast-days", "3"],
            check=False,
        )
        subprocess.run(
            [
                sys.executable,
                "src/ingest_miso.py",
                "--start",
                d_m2,
                "--end",
                d_m1,
                "--datasets",
                "da",
                "rt",
                "load_forecast",
            ],
            check=False,
        )

    feat_cols, direct_resid, comp_resid, spread_models = _load_models(models_dir)
    df = _build_target_features(target_date)
    if len(df) != 24:
        raise RuntimeError(f"Expected 24 target hours for {target_date}, got {len(df)}")

    X = df[feat_cols]
    issued_at = pd.Timestamp(datetime.now(timezone.utc))
    cutoff_utc = df["cutoff_utc"].iloc[0]
    before_cutoff = bool(issued_at <= cutoff_utc)

    # Primary: comp_resid (MEC + MCC + MLC residual quantiles summed)
    comp_sum = {f"p{q}": np.zeros(24, dtype=float) for q in QUANTILES}
    comp_p50_cols: dict[str, np.ndarray] = {}
    for comp in COMPONENTS:
        lag24 = df[f"{comp}_lag_24h"].to_numpy(dtype=float)
        for q in QUANTILES:
            ql = f"p{q}"
            pred = lag24 + comp_resid[comp][ql].predict(X)
            comp_sum[ql] += pred
            if q == 50:
                comp_p50_cols[f"{comp}_p50"] = pred

    carr = np.sort(np.column_stack([comp_sum["p10"], comp_sum["p50"], comp_sum["p90"]]), axis=1)

    # Secondary: direct_resid
    lmp_lag24 = df["da_lmp_lag_24h"].to_numpy(dtype=float)
    d_raw = {f"p{q}": lmp_lag24 + direct_resid[f"p{q}"].predict(X) for q in QUANTILES}
    darr = np.sort(np.column_stack([d_raw["p10"], d_raw["p50"], d_raw["p90"]]), axis=1)

    # v2 DA-RT Virtual Spread & Spike-Risk predictions
    if spread_models:
        s_raw = {ql: spread_models[ql].predict(X) for ql in ("p10", "p50", "p90")}
        sarr = np.sort(np.column_stack([s_raw["p10"], s_raw["p50"], s_raw["p90"]]), axis=1)
        spike_prob = spread_models["spike_clf"].predict_proba(X)[:, 1]
    else:
        sarr = np.full((24, 3), np.nan)
        spike_prob = np.full(24, np.nan)

    # Recommended virtual bid: INC (> $2) or selective DEC (< -$5), both with spike_prob < 15%
    bid_side = np.where(
        (sarr[:, 1] > 2.0) & (spike_prob < 0.15),
        "INC",
        np.where((sarr[:, 1] < -5.0) & (spike_prob < 0.15), "DEC", "SKIP"),
    )
    bid_mw = np.where(bid_side == "INC", 1.0, np.where(bid_side == "DEC", -1.0, 0.0))

    ct_dt = df["interval_start"].dt.tz_convert(CT_TZ)
    out = pd.DataFrame(
        {
            "operating_date": target_date.isoformat(),
            "est_he": df["est_he"].astype(int),
            "interval_start_utc": df["interval_start"],
            "interval_start_ct": ct_dt.dt.strftime("%Y-%m-%d %H:%M %Z"),
            "issued_at_utc": issued_at,
            "cutoff_utc": cutoff_utc,
            "before_cutoff": before_cutoff,
            "comp_resid_p10": np.round(carr[:, 0], 2),
            "comp_resid_p50": np.round(carr[:, 1], 2),
            "comp_resid_p90": np.round(carr[:, 2], 2),
            "direct_resid_p10": np.round(darr[:, 0], 2),
            "direct_resid_p50": np.round(darr[:, 1], 2),
            "direct_resid_p90": np.round(darr[:, 2], 2),
            "pred_mec_p50": np.round(comp_p50_cols["da_energy_p50"], 2),
            "pred_mcc_p50": np.round(comp_p50_cols["da_congestion_p50"], 2),
            "pred_mlc_p50": np.round(comp_p50_cols["da_loss_p50"], 2),
            "da_lmp_lag_24h": np.round(lmp_lag24, 2),
            "spread_p10": np.round(sarr[:, 0], 2),
            "spread_p50": np.round(sarr[:, 1], 2),
            "spread_p90": np.round(sarr[:, 2], 2),
            "spike_prob": np.round(spike_prob, 4),
            "bid_side": bid_side,
            "bid_mw": bid_mw,
            "lf_lrz1_mtlf": df["lf_lrz1_mtlf"],
            "wind_corridor_speed100_mean": np.round(df["wind_corridor_speed100_mean"], 2),
        }
    )

    # Save daily snapshot + append to persistent log
    daily_dir = reports_dir / "daily_forecasts"
    daily_dir.mkdir(parents=True, exist_ok=True)
    csv_path = daily_dir / f"forecast_{target_date.isoformat()}.csv"
    out.to_csv(csv_path, index=False)

    log_path = reports_dir / "daily_forecast_log.parquet"
    if log_path.exists():
        hist = pd.read_parquet(log_path)
        combined_log = pd.concat([hist, out], ignore_index=True)
        combined_log = combined_log.drop_duplicates(
            subset=["operating_date", "est_he", "issued_at_utc"],
            keep="last",
        )
    else:
        combined_log = out
    combined_log.to_parquet(log_path, index=False)

    print(f"\nMINN.HUB DA LMP Forecast — Operating Day {target_date.isoformat()} (fixed EST)")
    print(f"Issued: {issued_at.strftime('%Y-%m-%d %H:%M UTC')} | Cutoff: {cutoff_utc.strftime('%Y-%m-%d %H:%M UTC')} | Before cutoff: {before_cutoff}")
    print(out[["est_he", "interval_start_ct", "comp_resid_p10", "comp_resid_p50", "comp_resid_p90", "direct_resid_p50", "pred_mcc_p50", "da_lmp_lag_24h"]].to_string(index=False))
    print(f"\nSaved daily forecast -> {csv_path}")
    print(f"Updated forecast log -> {log_path} ({len(combined_log)} total rows)")
    return out


def parse_args() -> argparse.Namespace:
    tomorrow_ct = (pd.Timestamp.now(tz=CT_TZ) + pd.Timedelta(days=1)).date()
    parser = argparse.ArgumentParser(description="Generate tomorrow's 24-hour MINN.HUB DA LMP forecast.")
    parser.add_argument("--target-date", type=date.fromisoformat, default=tomorrow_ct, help="MISO operating date (YYYY-MM-DD).")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--offline", action="store_true", help="Use only cached local data (skip live API refresh).")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    predict_day(args.target_date, args.models_dir, args.reports_dir, offline=args.offline)


if __name__ == "__main__":
    main()
