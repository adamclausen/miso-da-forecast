"""Live $100,000 paper-trading ledger for pure financial DA-RT virtual bids.

Primary strategy (best v2 profit & Sharpe):
  `INC Only + Spike Filter (1 MW)` — sell DA / settle RT on hours where:
    - `spread_p50 > $2.00/MWh`
    - `spike_prob < 0.15` (avoids blow-up scarcity hours)
    - Fee baked in: `$0.50/MWh`

Compares every settled day directly against `Always INC (1 MW flat)`.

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

STARTING_CAPITAL = 100_000.0
FEE_PER_MWH = 0.50

logger = logging.getLogger(__name__)


def build_live_paper_ledger(
    log_path: Path = LOG_PATH,
    da_path: Path = DA_PATH,
    rt_path: Path = RT_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    summary: dict = {
        "starting_capital": STARTING_CAPITAL,
        "fee_per_mwh": FEE_PER_MWH,
        "total_logged_days": 0,
        "settled_days": 0,
        "pending_days": 0,
        "ending_equity": STARTING_CAPITAL,
        "total_net_pnl": 0.0,
        "total_fees": 0.0,
        "total_always_inc_pnl": 0.0,
        "return_pct": 0.0,
        "latest_plan": None,
    }

    if not log_path.exists():
        (reports_dir / "live_paper_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    log_df = pd.read_parquet(log_path)
    if log_df.empty:
        (reports_dir / "live_paper_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    log_df["interval_start_utc"] = pd.to_datetime(log_df["interval_start_utc"], utc=True)
    # Prefer rows that have v2 spread predictions, then before_cutoff=True, then latest issued
    has_spread = log_df["spread_p50"].notna().astype(int) if "spread_p50" in log_df.columns else pd.Series(0, index=log_df.index)
    log_df["_rank"] = has_spread * 10 + log_df["comp_resid_p50"].notna().astype(int) * 2 + log_df["before_cutoff"].astype(int)
    log_df = log_df.sort_values(["interval_start_utc", "_rank", "issued_at_utc"])
    log_df = log_df.drop_duplicates(subset=["interval_start_utc"], keep="last").drop(columns=["_rank"])

    da = pd.read_parquet(da_path)
    da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
    da = da[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last")

    rt = pd.read_parquet(rt_path)
    rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
    rt = rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt"}).drop_duplicates("interval_start_utc", keep="last")

    df = log_df.merge(da, on="interval_start_utc", how="left").merge(rt, on="interval_start_utc", how="left")

    rows: list[dict] = []
    for op_date, grp in df.groupby("operating_date", sort=True):
        grp = grp.sort_values("est_he")
        if len(grp) != 24:
            continue
        if "spread_p50" not in grp.columns or grp["spread_p50"].isna().all():
            continue

        s50 = grp["spread_p50"].to_numpy(dtype=float)
        mw = grp["bid_mw"].fillna(0.0).to_numpy(dtype=float) if "bid_mw" in grp.columns else np.where((s50 > 2.0), 1.0, 0.0)
        actual_da = grp["actual_da"].to_numpy(dtype=float)
        actual_rt = grp["actual_rt"].to_numpy(dtype=float)
        settled = (not np.isnan(actual_da).any()) and (not np.isnan(actual_rt).any())

        active_hrs = int((mw != 0).sum())
        exp_gross = float(np.sum(mw * s50))
        exp_fees = float(np.sum(np.abs(mw) * FEE_PER_MWH))
        exp_net = exp_gross - exp_fees

        actual_net = None
        actual_fees = None
        always_inc_net = None
        if settled:
            spread = actual_da - actual_rt
            actual_fees = float(np.sum(np.abs(mw) * FEE_PER_MWH))
            actual_net = float(np.sum(mw * spread) - actual_fees)
            always_inc_net = float(np.sum(spread) - 24.0 * FEE_PER_MWH)

        rows.append(
            {
                "operating_date": str(op_date),
                "status": "settled" if settled else "pending",
                "before_cutoff": bool(grp["before_cutoff"].all()),
                "active_hours": active_hrs,
                "total_mw": round(float(np.abs(mw).sum()), 1),
                "exp_net_pnl": round(exp_net, 2),
                "actual_net_pnl": round(actual_net, 2) if actual_net is not None else None,
                "actual_fees": round(actual_fees, 2) if actual_fees is not None else None,
                "always_inc_pnl": round(always_inc_net, 2) if always_inc_net is not None else None,
            }
        )

    ledger = pd.DataFrame(rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "live_paper_ledger.csv"
    pq_path = reports_dir / "live_paper_ledger.parquet"
    if not ledger.empty:
        ledger.to_csv(csv_path, index=False)
        ledger.to_parquet(pq_path, index=False)

    settled_df = ledger[ledger["status"] == "settled"] if not ledger.empty else pd.DataFrame()
    tot_net = float(settled_df["actual_net_pnl"].sum()) if not settled_df.empty else 0.0
    tot_fees = float(settled_df["actual_fees"].sum()) if not settled_df.empty else 0.0
    tot_inc = float(settled_df["always_inc_pnl"].sum()) if not settled_df.empty else 0.0

    summary = {
        "starting_capital": STARTING_CAPITAL,
        "fee_per_mwh": FEE_PER_MWH,
        "total_logged_days": int(len(ledger)),
        "settled_days": int(len(settled_df)),
        "pending_days": int((ledger["status"] == "pending").sum()) if not ledger.empty else 0,
        "ending_equity": round(STARTING_CAPITAL + tot_net, 2),
        "total_net_pnl": round(tot_net, 2),
        "total_fees": round(tot_fees, 2),
        "total_always_inc_pnl": round(tot_inc, 2),
        "return_pct": round((tot_net / STARTING_CAPITAL) * 100.0, 2),
        "latest_plan": rows[-1] if rows else None,
    }
    (reports_dir / "live_paper_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Updated v2 virtual paper ledger -> %s (%d days, %d settled)", csv_path, len(ledger), len(settled_df))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_live_paper_ledger()
