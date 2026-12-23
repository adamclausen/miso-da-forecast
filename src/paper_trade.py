"""Paper-trading & virtual battery simulator for MINN.HUB.

Evaluates two hypothetical benchmarks over the Phase 3 walk-forward
out-of-sample period (`reports/oof_predictions.parquet`, strictly leak-free):

  1. Virtual DA vs. RT Spread (10 MW hypothetical position):
     - `always_inc`:         Sell DA / Buy RT every hour (DA - RT)
     - `persistence_d2`:     Follow sign of D-2 same-hour DA-RT spread
     - `model_vs_rt_lag48`:  INC if comp_resid_p50 > rt_lmp_lag_48h + $5,
                             DEC if comp_resid_p50 < rt_lmp_lag_48h - $5
     - `model_qband_filter`: INC only if comp_resid_p10 > rt_lmp_lag_48h,
                             DEC only if comp_resid_p90 < rt_lmp_lag_48h
     Reports both uncapped P&L (showing real MISO tail-spike risk) and
     risk-capped P&L (+/- $200/MWh illustrative cap).

  2. Virtual Battery Simulator (100 MW / 400 MWh, 4-hr, 85% RTE, 1 cycle/day):
     Daily P&L = 100 MW * (0.85 * sum(P_dis[4 hrs]) - sum(P_chg[4 hrs]))
     Compares 4 dispatch policies settled at realized DA LMP:
       - `perfect_hindsight`: Upper bound (oracle)
       - `model_comp_resid`:  Optimal 4 charge + 4 discharge hrs from P50 forecast
       - `naive_d1_dispatch`: Optimal hours from D-1 actual DA curve
       - `fixed_heuristic`:   Charge HE 2..5, discharge HE 18..21

Paper trading only — no live orders.

Usage:
  python src/paper_trade.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OOF_PATH = Path("reports/oof_predictions.parquet")
FEATURES_PATH = Path("data/processed/features_hourly.parquet")
REPORTS_DIR = Path("reports")

EST_TZ = "Etc/GMT+5"

# Battery specs (per PLAN.md)
BATT_MW = 100.0
BATT_HRS = 4
BATT_RTE = 0.85

# Virtual spread specs
VIRTUAL_MW = 10.0
SPREAD_DEADBAND = 5.0
RISK_CAP = 200.0

logger = logging.getLogger(__name__)


def _daily_sharpe(daily_pnl: pd.Series) -> float:
    s = daily_pnl.std(ddof=1)
    if s == 0 or np.isnan(s):
        return 0.0
    return float((daily_pnl.mean() / s) * np.sqrt(365.0))


def _max_drawdown(cum_pnl: pd.Series) -> float:
    peak = cum_pnl.cummax()
    dd = cum_pnl - peak
    return float(dd.min())


def _dispatch_battery_day(
    signal_prices: np.ndarray,
    settle_prices: np.ndarray,
    est_he: np.ndarray,
    mode: str = "argmax",
) -> float:
    """Compute single-day 100 MW / 400 MWh / 85% RTE battery P&L ($)."""
    if len(signal_prices) < 24:
        return 0.0

    if mode == "fixed":
        chg_mask = np.isin(est_he, [2, 3, 4, 5])
        dis_mask = np.isin(est_he, [18, 19, 20, 21])
        chg_idx = np.where(chg_mask)[0]
        dis_idx = np.where(dis_mask)[0]
        if len(chg_idx) != BATT_HRS or len(dis_idx) != BATT_HRS:
            return 0.0
        # Always run fixed heuristic
        return float(BATT_MW * (BATT_RTE * settle_prices[dis_idx].sum() - settle_prices[chg_idx].sum()))

    order = np.argsort(signal_prices)
    chg_idx = order[:BATT_HRS]
    dis_idx = order[-BATT_HRS:]
    expected_margin = BATT_RTE * signal_prices[dis_idx].sum() - signal_prices[chg_idx].sum()
    if expected_margin <= 0.0:
        return 0.0
    return float(BATT_MW * (BATT_RTE * settle_prices[dis_idx].sum() - settle_prices[chg_idx].sum()))


def run_paper_trade(
    oof_path: Path = OOF_PATH,
    features_path: Path = FEATURES_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    oof = pd.read_parquet(oof_path)
    feat = pd.read_parquet(
        features_path,
        columns=["interval_start", "est_he", "rt_lmp", "da_rt_spread", "rt_lmp_lag_48h", "da_rt_spread_lag_48h"],
    )
    df = oof.merge(feat, on="interval_start", how="left").dropna(subset=["rt_lmp", "rt_lmp_lag_48h"]).copy()
    df = df.sort_values("interval_start").reset_index(drop=True)
    n_days = int(df["operating_date"].nunique())

    # ------------------------------------------------------------------
    # 1. Virtual DA vs. RT Spread Strategies (10 MW)
    # ------------------------------------------------------------------
    raw_inc_spread = df["da_lmp"] - df["rt_lmp"]  # +1 = sell DA (INC), -1 = buy DA (DEC)
    capped_inc_spread = raw_inc_spread.clip(lower=-RISK_CAP, upper=RISK_CAP)

    df["sig_always_inc"] = 1.0
    df["sig_persistence_d2"] = np.sign(df["da_rt_spread_lag_48h"]).fillna(0.0)
    df["sig_model_vs_rt_lag48"] = np.where(
        df["comp_resid_p50"] > df["rt_lmp_lag_48h"] + SPREAD_DEADBAND,
        1.0,
        np.where(df["comp_resid_p50"] < df["rt_lmp_lag_48h"] - SPREAD_DEADBAND, -1.0, 0.0),
    )
    df["sig_model_qband_filter"] = np.where(
        df["comp_resid_p10"] > df["rt_lmp_lag_48h"],
        1.0,
        np.where(df["comp_resid_p90"] < df["rt_lmp_lag_48h"], -1.0, 0.0),
    )

    spread_strategies = ("always_inc", "persistence_d2", "model_vs_rt_lag48", "model_qband_filter")
    spread_metrics: dict = {}
    daily_spread_df = pd.DataFrame({"operating_date": sorted(df["operating_date"].unique())})

    for s_name in spread_strategies:
        sig = df[f"sig_{s_name}"]
        hr_pnl = VIRTUAL_MW * sig * raw_inc_spread
        hr_pnl_cap = VIRTUAL_MW * sig * capped_inc_spread
        active = sig != 0
        win_rate = float((hr_pnl[active] > 0).mean()) if active.any() else 0.0

        d_pnl = hr_pnl.groupby(df["operating_date"]).sum()
        d_pnl_cap = hr_pnl_cap.groupby(df["operating_date"]).sum()
        daily_spread_df[s_name] = daily_spread_df["operating_date"].map(d_pnl).fillna(0.0)
        daily_spread_df[f"{s_name}_capped"] = daily_spread_df["operating_date"].map(d_pnl_cap).fillna(0.0)

        spread_metrics[s_name] = {
            "active_hours": int(active.sum()),
            "total_pnl": round(float(hr_pnl.sum()), 2),
            "total_pnl_capped": round(float(hr_pnl_cap.sum()), 2),
            "win_rate": round(win_rate, 3),
            "sharpe_daily": round(_daily_sharpe(d_pnl), 2),
            "sharpe_capped": round(_daily_sharpe(d_pnl_cap), 2),
            "worst_hour_pnl": round(float(hr_pnl.min()), 2),
            "max_drawdown": round(_max_drawdown(d_pnl.cumsum()), 2),
        }

    # ------------------------------------------------------------------
    # 2. Virtual Battery Simulator (100 MW / 400 MWh / 85% RTE)
    # ------------------------------------------------------------------
    batt_rows: list[dict] = []
    for op_date, grp in df.groupby("operating_date", sort=True):
        if len(grp) != 24:
            continue
        actual_da = grp["da_lmp"].to_numpy(dtype=float)
        actual_rt = grp["rt_lmp"].to_numpy(dtype=float)
        est_he = grp["est_he"].to_numpy(dtype=int)

        row = {
            "operating_date": op_date,
            "perfect_hindsight": _dispatch_battery_day(actual_da, actual_da, est_he),
            "model_comp_resid": _dispatch_battery_day(grp["comp_resid_p50"].to_numpy(dtype=float), actual_da, est_he),
            "model_direct_resid": _dispatch_battery_day(grp["direct_resid_p50"].to_numpy(dtype=float), actual_da, est_he),
            "naive_d1_dispatch": _dispatch_battery_day(grp["da_lmp_lag_24h"].to_numpy(dtype=float), actual_da, est_he),
            "fixed_heuristic": _dispatch_battery_day(actual_da, actual_da, est_he, mode="fixed"),
            # Also track realized RT settlement sensitivity for model dispatch
            "model_comp_resid_rt": _dispatch_battery_day(grp["comp_resid_p50"].to_numpy(dtype=float), actual_rt, est_he),
        }
        batt_rows.append(row)

    batt_df = pd.DataFrame(batt_rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    batt_df.to_parquet(reports_dir / "battery_daily_pnl.parquet", index=False)

    oracle_total = float(batt_df["perfect_hindsight"].sum())
    batt_policies = ("perfect_hindsight", "model_comp_resid", "model_direct_resid", "naive_d1_dispatch", "fixed_heuristic")
    battery_metrics: dict = {}
    for pol in batt_policies:
        s = batt_df[pol]
        total = float(s.sum())
        avg_day = float(s.mean())
        # $/kW-month = total / (100,000 kW) / (n_days / 30.4375)
        kw_month = total / (BATT_MW * 1000.0) / (len(batt_df) / 30.4375)
        capture = (total / oracle_total) if oracle_total > 0 else 0.0
        battery_metrics[pol] = {
            "days": int(len(batt_df)),
            "active_days": int((s != 0).sum()),
            "total_pnl": round(total, 2),
            "avg_daily_pnl": round(avg_day, 2),
            "usd_per_kw_month": round(kw_month, 2),
            "capture_pct": round(capture * 100.0, 1),
            "max_drawdown": round(_max_drawdown(s.cumsum()), 2),
            "sharpe_daily": round(_daily_sharpe(s), 2),
        }

    # Diagnostic figure
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5))

    dt_b = pd.to_datetime(batt_df["operating_date"])
    ax = axes[0]
    for pol, lbl in [
        ("perfect_hindsight", "Perfect Hindsight (Upper Bound)"),
        ("model_comp_resid", "Model Dispatch (comp_resid P50)"),
        ("model_direct_resid", "Model Dispatch (direct_resid P50)"),
        ("naive_d1_dispatch", "Naive D-1 Dispatch"),
        ("fixed_heuristic", "Fixed Heuristic (Chg HE 2–5 / Dis HE 18–21)"),
    ]:
        ax.plot(dt_b, batt_df[pol].cumsum() / 1e6, label=lbl, linewidth=1.8 if "comp_resid" in pol or "perfect" in pol else 1.2)
    ax.set_ylabel("Cumulative P&L ($M)")
    ax.set_title("Virtual Battery Cumulative P&L (100 MW / 400 MWh, 85% RTE, DA Settlement)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    dt_s = pd.to_datetime(daily_spread_df["operating_date"])
    ax = axes[1]
    for s_name, lbl in [
        ("always_inc", "Always INC (DA - RT)"),
        ("persistence_d2", "Persistence (D-2 Spread)"),
        ("model_vs_rt_lag48", "Model vs RT Lag-48h ($5 deadband)"),
        ("model_qband_filter", "Model Q-Band Filter (P10/P90)"),
    ]:
        ax.plot(dt_s, daily_spread_df[f"{s_name}_capped"].cumsum() / 1e3, label=f"{lbl} [capped]", linewidth=1.5)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_ylabel("Cumulative P&L ($K, ±$200 cap)")
    ax.set_title("Virtual DA vs. RT Spread Cumulative P&L (10 MW, Capped View)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = reports_dir / "phase4_paper_trading.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    metrics = {
        "n_days": n_days,
        "start_date": str(df["operating_date"].min()),
        "end_date": str(df["operating_date"].max()),
        "battery_specs": {"mw": BATT_MW, "hours": BATT_HRS, "rte": BATT_RTE},
        "virtual_spread_specs": {"mw": VIRTUAL_MW, "deadband": SPREAD_DEADBAND, "risk_cap": RISK_CAP},
        "virtual_battery": battery_metrics,
        "virtual_spread": spread_metrics,
    }
    out_json = reports_dir / "paper_trade_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"\nPaper Trading Backtest ({len(batt_df)} complete days: {metrics['start_date']} -> {metrics['end_date']})")
    print("\n1) VIRTUAL BATTERY (100 MW / 400 MWh, 85% RTE, DA Settlement):")
    print(f"  {'Policy':<22} {'Total P&L':>14} {'$/Day':>10} {'$/kW-mo':>9} {'Oracle%':>8} {'MaxDD':>12}")
    for pol in batt_policies:
        m = battery_metrics[pol]
        print(f"  {pol:<22} ${m['total_pnl']:>13,.0f} ${m['avg_daily_pnl']:>9,.0f} ${m['usd_per_kw_month']:>8.2f} {m['capture_pct']:>7.1f}% ${m['max_drawdown']:>11,.0f}")

    print("\n2) VIRTUAL DA vs. RT SPREAD (10 MW):")
    print(f"  {'Strategy':<22} {'ActiveHrs':>9} {'Uncapped':>12} {'Capped±200':>12} {'WinRate':>8} {'WorstHr':>11}")
    for s_name in spread_strategies:
        m = spread_metrics[s_name]
        print(f"  {s_name:<22} {m['active_hours']:>9,} ${m['total_pnl']:>11,.0f} ${m['total_pnl_capped']:>11,.0f} {m['win_rate']:>7.3f} ${m['worst_hour_pnl']:>10,.0f}")

    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved chart   -> {plot_path}")
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run MINN.HUB paper-trading and virtual battery backtest.")
    parser.add_argument("--oof-path", type=Path, default=OOF_PATH)
    parser.add_argument("--features-path", type=Path, default=FEATURES_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    run_paper_trade(args.oof_path, args.features_path, args.reports_dir)


if __name__ == "__main__":
    main()
