"""Live ongoing paper-trading ledger for MINN.HUB.

Turns logged daily forecasts (`reports/daily_forecast_log.parquet`) into a
real-time, auditable paper-trading track record:

  1. Virtual Battery (100 MW / 400 MWh, 4-hr, 85% RTE, 1 cycle/day):
     - Dispatches charge/discharge hours from `comp_resid_p50` (before cutoff).
     - Once actual DA LMP clears, settles P&L vs. `perfect_hindsight`,
       `fixed_heuristic` (HE 2-5 / 18-21), and `naive_d1_dispatch`.

  2. Virtual DA vs. RT Spread (10 MW hypothetical):
     - Tracks `always_inc` (DA - RT) and `model_qband_filter`
       (INC when p10 > rt_lag48, DEC when p90 < rt_lag48).

Outputs:
  - reports/live_paper_ledger.csv
  - reports/live_paper_ledger.parquet
  - reports/live_paper_summary.json

Paper trading only — no live orders.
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
REPORTS_DIR = Path("reports")

BATT_MW = 100.0
BATT_HRS = 4
BATT_RTE = 0.85
VIRTUAL_MW = 10.0

logger = logging.getLogger(__name__)


def _battery_plan(prices: np.ndarray, est_he: np.ndarray, mode: str = "argmax") -> tuple[list[int], list[int], float]:
    """Return (charge_he_list, discharge_he_list, expected_pnl_usd)."""
    if len(prices) < 24 or np.isnan(prices).any():
        return [], [], 0.0

    if mode == "fixed":
        chg_hrs = [2, 3, 4, 5]
        dis_hrs = [18, 19, 20, 21]
        chg_idx = np.where(np.isin(est_he, chg_hrs))[0]
        dis_idx = np.where(np.isin(est_he, dis_hrs))[0]
        if len(chg_idx) != BATT_HRS or len(dis_idx) != BATT_HRS:
            return [], [], 0.0
        exp_pnl = float(BATT_MW * (BATT_RTE * prices[dis_idx].sum() - prices[chg_idx].sum()))
        return chg_hrs, dis_hrs, exp_pnl

    order = np.argsort(prices)
    chg_idx = order[:BATT_HRS]
    dis_idx = order[-BATT_HRS:]
    exp_pnl = float(BATT_MW * (BATT_RTE * prices[dis_idx].sum() - prices[chg_idx].sum()))
    if exp_pnl <= 0.0:
        return [], [], 0.0
    chg_hrs = sorted(int(est_he[i]) for i in chg_idx)
    dis_hrs = sorted(int(est_he[i]) for i in dis_idx)
    return chg_hrs, dis_hrs, exp_pnl


def _settle_hours(chg_hrs: list[int], dis_hrs: list[int], est_he: np.ndarray, settle_prices: np.ndarray) -> float | None:
    if not chg_hrs or not dis_hrs:
        return 0.0
    if np.isnan(settle_prices).any():
        return None
    chg_idx = np.where(np.isin(est_he, chg_hrs))[0]
    dis_idx = np.where(np.isin(est_he, dis_hrs))[0]
    if len(chg_idx) != BATT_HRS or len(dis_idx) != BATT_HRS:
        return None
    return float(BATT_MW * (BATT_RTE * settle_prices[dis_idx].sum() - settle_prices[chg_idx].sum()))


def build_live_paper_ledger(
    log_path: Path = LOG_PATH,
    da_path: Path = DA_PATH,
    rt_path: Path = RT_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    summary: dict = {
        "total_logged_days": 0,
        "settled_days": 0,
        "pending_days": 0,
        "total_battery_pnl": 0.0,
        "total_heuristic_pnl": 0.0,
        "total_oracle_pnl": 0.0,
        "oracle_capture_pct": None,
        "total_always_inc_pnl": 0.0,
        "total_qband_pnl": 0.0,
        "latest_plan": None,
    }

    if not log_path.exists():
        logger.info("No forecast log yet at %s", log_path)
        (reports_dir / "live_paper_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    log_df = pd.read_parquet(log_path)
    if log_df.empty:
        (reports_dir / "live_paper_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    log_df["interval_start_utc"] = pd.to_datetime(log_df["interval_start_utc"], utc=True)
    # Deduplicate keeping the latest valid (non-null) forecast per hour, preferring before_cutoff=True
    log_df["_has_pred"] = log_df["comp_resid_p50"].notna().astype(int)
    log_df = log_df.sort_values(["interval_start_utc", "_has_pred", "before_cutoff", "issued_at_utc"])
    log_df = log_df.drop_duplicates(subset=["interval_start_utc"], keep="last").drop(columns=["_has_pred"])

    da = pd.read_parquet(da_path)
    da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
    da = da[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last")

    rt = pd.read_parquet(rt_path)
    rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
    rt_cur = rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt"}).drop_duplicates("interval_start_utc", keep="last")
    # Lagged RT (strictly D-2 = 48h prior) for virtual spread signals
    rt_lag48 = rt_cur.copy()
    rt_lag48["interval_start_utc"] = rt_lag48["interval_start_utc"] + pd.Timedelta(hours=48)
    rt_lag48 = rt_lag48.rename(columns={"actual_rt": "rt_lag_48h"})

    df = (
        log_df.merge(da, on="interval_start_utc", how="left")
        .merge(rt_cur, on="interval_start_utc", how="left")
        .merge(rt_lag48, on="interval_start_utc", how="left")
    )

    rows: list[dict] = []
    for op_date, grp in df.groupby("operating_date", sort=True):
        grp = grp.sort_values("est_he")
        if len(grp) != 24:
            continue
        est_he = grp["est_he"].to_numpy(dtype=int)
        pred_p50 = grp["comp_resid_p50"].to_numpy(dtype=float)
        pred_p10 = grp["comp_resid_p10"].to_numpy(dtype=float)
        pred_p90 = grp["comp_resid_p90"].to_numpy(dtype=float)
        lag24 = grp["da_lmp_lag_24h"].to_numpy(dtype=float)
        actual_da = grp["actual_da"].to_numpy(dtype=float)
        actual_rt = grp["actual_rt"].to_numpy(dtype=float)
        rt_l48 = grp["rt_lag_48h"].to_numpy(dtype=float)
        before_cutoff = bool(grp["before_cutoff"].all())

        chg_m, dis_m, exp_pnl = _battery_plan(pred_p50, est_he)
        chg_h, dis_h, _ = _battery_plan(pred_p50, est_he, mode="fixed")
        chg_n, dis_n, _ = _battery_plan(lag24, est_he)
        settled_da = not np.isnan(actual_da).any()
        settled_rt = not np.isnan(actual_rt).any()

        batt_pnl = _settle_hours(chg_m, dis_m, est_he, actual_da) if settled_da else None
        heur_pnl = _settle_hours(chg_h, dis_h, est_he, actual_da) if settled_da else None
        naive_pnl = _settle_hours(chg_n, dis_n, est_he, actual_da) if settled_da else None
        oracle_pnl = None
        if settled_da:
            co, do, _ = _battery_plan(actual_da, est_he)
            oracle_pnl = _settle_hours(co, do, est_he, actual_da)

        # Virtual DA vs. RT signals (10 MW)
        inc_hrs = [int(est_he[i]) for i in range(24) if not np.isnan(rt_l48[i]) and pred_p10[i] > rt_l48[i]]
        dec_hrs = [int(est_he[i]) for i in range(24) if not np.isnan(rt_l48[i]) and pred_p90[i] < rt_l48[i]]

        always_inc_pnl = None
        qband_pnl = None
        if settled_da and settled_rt:
            spread = actual_da - actual_rt
            always_inc_pnl = float(VIRTUAL_MW * spread.sum())
            sig = np.where(
                (~np.isnan(rt_l48)) & (pred_p10 > rt_l48),
                1.0,
                np.where((~np.isnan(rt_l48)) & (pred_p90 < rt_l48), -1.0, 0.0),
            )
            qband_pnl = float(VIRTUAL_MW * (sig * spread).sum())

        status = "settled" if settled_da else "pending"
        rows.append(
            {
                "operating_date": str(op_date),
                "status": status,
                "before_cutoff": before_cutoff,
                "chg_he": str(chg_m),
                "dis_he": str(dis_m),
                "exp_batt_pnl": round(exp_pnl, 2),
                "actual_batt_pnl": round(batt_pnl, 2) if batt_pnl is not None else None,
                "heuristic_pnl": round(heur_pnl, 2) if heur_pnl is not None else None,
                "naive_d1_pnl": round(naive_pnl, 2) if naive_pnl is not None else None,
                "oracle_pnl": round(oracle_pnl, 2) if oracle_pnl is not None else None,
                "qband_inc_he": str(inc_hrs),
                "qband_dec_he": str(dec_hrs),
                "always_inc_pnl": round(always_inc_pnl, 2) if always_inc_pnl is not None else None,
                "qband_pnl": round(qband_pnl, 2) if qband_pnl is not None else None,
            }
        )

    ledger = pd.DataFrame(rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "live_paper_ledger.csv"
    pq_path = reports_dir / "live_paper_ledger.parquet"
    ledger.to_csv(csv_path, index=False)
    ledger.to_parquet(pq_path, index=False)

    settled = ledger[ledger["status"] == "settled"]
    tot_batt = float(settled["actual_batt_pnl"].sum()) if not settled.empty else 0.0
    tot_heur = float(settled["heuristic_pnl"].sum()) if not settled.empty else 0.0
    tot_orac = float(settled["oracle_pnl"].sum()) if not settled.empty else 0.0
    tot_inc = float(settled["always_inc_pnl"].dropna().sum()) if not settled.empty else 0.0
    tot_qb = float(settled["qband_pnl"].dropna().sum()) if not settled.empty else 0.0

    summary = {
        "total_logged_days": int(len(ledger)),
        "settled_days": int(len(settled)),
        "pending_days": int((ledger["status"] == "pending").sum()),
        "total_battery_pnl": round(tot_batt, 2),
        "total_heuristic_pnl": round(tot_heur, 2),
        "total_oracle_pnl": round(tot_orac, 2),
        "oracle_capture_pct": round((tot_batt / tot_orac) * 100.0, 1) if tot_orac > 0 else None,
        "total_always_inc_pnl": round(tot_inc, 2),
        "total_qband_pnl": round(tot_qb, 2),
        "latest_plan": rows[-1] if rows else None,
    }
    (reports_dir / "live_paper_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Updated live paper ledger -> %s (%d days, %d settled)", csv_path, len(ledger), len(settled))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_live_paper_ledger()
