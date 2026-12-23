"""Score logged daily forecasts against realized MISO DA and RT prices.

Joins `reports/daily_forecast_log.parquet` against `data/raw/miso/da_hourly_lmp.parquet`
and `data/raw/miso/rt_hourly_lmp.parquet`, writes `reports/live_scores.parquet`,
and updates `reports/live_metrics.json` (including a trailing-14-day drift alert).

Usage:
  python src/score_daily.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOG_PATH = Path("reports/daily_forecast_log.parquet")
DA_PATH = Path("data/raw/miso/da_hourly_lmp.parquet")
RT_PATH = Path("data/raw/miso/rt_hourly_lmp.parquet")
MODEL_METRICS_PATH = Path("reports/model_metrics.json")
OUT_SCORES_PATH = Path("reports/live_scores.parquet")
OUT_METRICS_PATH = Path("reports/live_metrics.json")

DRIFT_RATIO_THRESHOLD = 1.5

logger = logging.getLogger(__name__)


def score_live_forecasts() -> dict:
    baseline_mae = 10.32
    if MODEL_METRICS_PATH.exists():
        mm = json.loads(MODEL_METRICS_PATH.read_text())
        baseline_mae = float(mm.get("overall", {}).get("comp_resid", {}).get("mae", baseline_mae))

    metrics: dict = {
        "scored_rows": 0,
        "scored_days": 0,
        "baseline_oof_mae": round(baseline_mae, 3),
        "live_mae": None,
        "trailing_14d_mae": None,
        "live_coverage_80": None,
        "before_cutoff_pct": None,
        "drift_alert": False,
        "drift_message": "No settled live forecasts yet — accumulating track record.",
    }

    if not LOG_PATH.exists():
        OUT_METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
        logger.info("No forecast log found yet at %s", LOG_PATH)
        return metrics

    log_df = pd.read_parquet(LOG_PATH)
    if log_df.empty:
        OUT_METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
        return metrics

    log_df["interval_start_utc"] = pd.to_datetime(log_df["interval_start_utc"], utc=True)
    # Keep the latest forecast issued for each operating hour (preferring before_cutoff=True if present)
    log_df = log_df.sort_values(["interval_start_utc", "before_cutoff", "issued_at_utc"])
    log_df = log_df.drop_duplicates(subset=["interval_start_utc"], keep="last")

    da = pd.read_parquet(DA_PATH)
    da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
    da = da[["interval_start_utc", "LMP", "Energy", "Congestion", "Loss"]].rename(
        columns={
            "LMP": "actual_da_lmp",
            "Energy": "actual_da_mec",
            "Congestion": "actual_da_mcc",
            "Loss": "actual_da_mlc",
        }
    )

    rt = pd.read_parquet(RT_PATH)
    rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
    rt = rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt_lmp"})

    scored = log_df.merge(da, on="interval_start_utc", how="inner").merge(rt, on="interval_start_utc", how="left")
    if scored.empty:
        OUT_METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
        logger.info("No logged forecasts have realized DA LMPs yet.")
        return metrics

    scored["abs_err_comp"] = (scored["actual_da_lmp"] - scored["comp_resid_p50"]).abs()
    scored["abs_err_direct"] = (scored["actual_da_lmp"] - scored["direct_resid_p50"]).abs()
    scored["in_p10_p90"] = (
        (scored["actual_da_lmp"] >= scored["comp_resid_p10"])
        & (scored["actual_da_lmp"] <= scored["comp_resid_p90"])
    ).astype(int)
    scored = scored.sort_values("interval_start_utc").reset_index(drop=True)

    OUT_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(OUT_SCORES_PATH, index=False)

    live_mae = float(scored["abs_err_comp"].mean())
    cov80 = float(scored["in_p10_p90"].mean())
    before_pct = float(scored["before_cutoff"].mean() * 100.0) if "before_cutoff" in scored.columns else 0.0

    # Trailing 14 days
    cutoff_14d = scored["interval_start_utc"].max() - pd.Timedelta(days=14)
    recent = scored[scored["interval_start_utc"] >= cutoff_14d]
    t14_mae = float(recent["abs_err_comp"].mean()) if len(recent) >= 24 else None

    drift = False
    msg = "Forecast accuracy within normal range."
    if t14_mae is not None and len(recent) >= 168:  # Require >= 7 days before raising drift alert
        if t14_mae > DRIFT_RATIO_THRESHOLD * baseline_mae:
            drift = True
            msg = f"DRIFT ALERT: Trailing 14d MAE (${t14_mae:.2f}) > {DRIFT_RATIO_THRESHOLD:.1f}x baseline (${baseline_mae:.2f}). Consider checking regime shift / v2 features."
    elif t14_mae is not None:
        msg = f"Collecting initial live track record ({scored['operating_date'].nunique()} settled days so far)."

    metrics = {
        "scored_rows": int(len(scored)),
        "scored_days": int(scored["operating_date"].nunique()),
        "baseline_oof_mae": round(baseline_mae, 3),
        "live_mae": round(live_mae, 3),
        "trailing_14d_mae": round(t14_mae, 3) if t14_mae is not None else None,
        "live_coverage_80": round(cov80, 3),
        "before_cutoff_pct": round(before_pct, 1),
        "drift_alert": drift,
        "drift_message": msg,
    }
    OUT_METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    logger.info("Scored %d live rows (%d days) | live_mae=$%.2f | cov80=%.3f | drift=%s", len(scored), metrics["scored_days"], live_mae, cov80, drift)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    score_live_forecasts()
