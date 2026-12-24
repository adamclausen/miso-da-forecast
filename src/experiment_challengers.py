"""Parallel A/B/C/D walk-forward ablation test:
  A_baseline:     Current v2 feature set (86 features)
  B_plus_wind:    A + MISO regional wind generation forecast (North & MISO MW, <= cutoff)
  C_plus_gas:     A + FRED Henry Hub daily natural gas price (<= D-2) + 7d change
  D_wind_and_gas: A + both wind forecast and Henry Hub gas

Reuses the exact same 18 expanding-window walk-forward folds and $100K account
evaluation ($0.50/MWh fee, INC Only + Spike Filter 1 MW primary rule).

Output:
  reports/challenger_ablation.json
"""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from features import get_feature_columns

FEATURES_PATH = Path("data/processed/features_hourly.parquet")
WIND_PATH = Path("data/raw/miso/wind_forecast.parquet")
GAS_PATH = Path("data/raw/gas/henry_hub.parquet")
OUT_JSON = Path("reports/challenger_ablation.json")

TAIL_THRESHOLD = 100.0
STARTING_CAPITAL = 100_000.0
FEE_PER_MWH = 0.50

HGB_REG_PARAMS = dict(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=50,
    l2_regularization=10.0,
    max_features=0.8,
    random_state=42,
)

HGB_CLF_PARAMS = dict(
    max_iter=250,
    learning_rate=0.05,
    max_leaf_nodes=25,
    min_samples_leaf=50,
    l2_regularization=10.0,
    max_features=0.8,
    random_state=42,
)

logger = logging.getLogger(__name__)


def _build_folds(unique_dates: list, initial_train_days: int = 180, test_days: int = 30) -> list[tuple[list, list]]:
    folds: list[tuple[list, list]] = []
    idx = initial_train_days
    while idx < len(unique_dates):
        tr = unique_dates[:idx]
        te = unique_dates[idx : idx + test_days]
        if len(te) < 5:
            break
        folds.append((tr, te))
        idx += test_days
    return folds


def _attach_extras(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    out = df.copy()
    wind_cols: list[str] = []
    gas_cols: list[str] = []

    # 1. MISO Wind Forecast — strictly Publish Time <= cutoff_utc
    if WIND_PATH.exists():
        wf = pd.read_parquet(WIND_PATH)
        wf["Interval Start"] = pd.to_datetime(wf["Interval Start"], utc=True)
        wf["Publish Time"] = pd.to_datetime(wf["Publish Time"], utc=True)
        keys = out[["interval_start", "cutoff_utc"]].rename(columns={"interval_start": "Interval Start"})
        m = keys.merge(
            wf[["Interval Start", "Publish Time", "North", "Central", "MISO"]],
            on="Interval Start",
            how="left",
        )
        m = m[m["Publish Time"] <= m["cutoff_utc"]].copy()
        m = m.sort_values(["Interval Start", "Publish Time"]).drop_duplicates("Interval Start", keep="last")
        m = m.rename(
            columns={
                "Interval Start": "interval_start",
                "North": "wf_north_mw",
                "Central": "wf_central_mw",
                "MISO": "wf_miso_mw",
            }
        )
        out = out.merge(m[["interval_start", "wf_north_mw", "wf_central_mw", "wf_miso_mw"]], on="interval_start", how="left")
        out["wf_north_share"] = out["wf_north_mw"] / out["wf_miso_mw"].replace(0, np.nan)
        out["wf_north_ramp_1h"] = out["wf_north_mw"].diff(1)
        out["wf_north_diff_24h"] = out["wf_north_mw"].diff(24)
        wind_cols = ["wf_north_mw", "wf_central_mw", "wf_miso_mw", "wf_north_share", "wf_north_ramp_1h", "wf_north_diff_24h"]
        cov = float(out["wf_north_mw"].notna().mean() * 100)
        logger.info("Attached MISO wind forecast (leak-free <= cutoff): coverage=%.1f%%", cov)

    # 2. FRED Henry Hub daily spot gas — strictly <= operating_date - 2 days
    if GAS_PATH.exists():
        gas = pd.read_parquet(GAS_PATH)
        gas["gas_date"] = pd.to_datetime(gas["gas_date"])
        gas = gas.set_index("gas_date").sort_index()
        full_days = pd.date_range(gas.index.min(), pd.Timestamp(out["operating_date"].max()), freq="D")
        gas_daily = gas.reindex(full_days).ffill()
        gas_daily["hh_gas_diff_7d"] = gas_daily["hh_price"].diff(7)
        gas_daily["hh_gas_roll_std_14d"] = gas_daily["hh_price"].rolling(14, min_periods=5).std()
        gas_daily.index = gas_daily.index.date

        # Lookup strictly D-2
        d_m2 = out["operating_date"].apply(lambda d: d - timedelta(days=2))
        out["hh_gas_price"] = d_m2.map(gas_daily["hh_price"])
        out["hh_gas_diff_7d"] = d_m2.map(gas_daily["hh_gas_diff_7d"])
        out["hh_gas_roll_std_14d"] = d_m2.map(gas_daily["hh_gas_roll_std_14d"])
        if "lf_lrz1_mtlf" in out.columns:
            out["hh_gas_x_lrz1_load"] = out["hh_gas_price"] * out["lf_lrz1_mtlf"] / 1000.0
        gas_cols = [c for c in ("hh_gas_price", "hh_gas_diff_7d", "hh_gas_roll_std_14d", "hh_gas_x_lrz1_load") if c in out.columns]
        cov = float(out["hh_gas_price"].notna().mean() * 100)
        logger.info("Attached Henry Hub gas (leak-free <= D-2): coverage=%.1f%%", cov)

    return out, wind_cols, gas_cols


def _run_fold_variant(
    f_idx: int,
    df: pd.DataFrame,
    cols: list[str],
    train_d: list,
    test_d: list,
) -> tuple[int, pd.DataFrame]:
    tr_mask = df["operating_date"].isin(train_d)
    te_mask = df["operating_date"].isin(test_d)
    X_tr, X_te = df.loc[tr_mask, cols], df.loc[te_mask, cols]
    y_tr = df.loc[tr_mask, "da_rt_spread"]
    tail_tr = (y_tr.abs() > TAIL_THRESHOLD).astype(int)

    out = df.loc[te_mask, ["interval_start", "operating_date", "da_rt_spread"]].copy()
    m = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS)
    m.fit(X_tr, y_tr)
    out["spread_p50"] = m.predict(X_te)

    if tail_tr.nunique() > 1:
        clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
        clf.fit(X_tr, tail_tr)
        out["spike_prob"] = clf.predict_proba(X_te)[:, 1]
    else:
        out["spike_prob"] = float(tail_tr.mean())
    return f_idx, out


def _evaluate_variant(name: str, oof: pd.DataFrame, n_features: int) -> dict:
    spread = oof["da_rt_spread"].to_numpy(dtype=float)
    p50 = oof["spread_p50"].to_numpy(dtype=float)
    sp = oof["spike_prob"].to_numpy(dtype=float)
    y_tail = (np.abs(spread) > TAIL_THRESHOLD).astype(int)

    mae = float(np.mean(np.abs(spread - p50)))
    auc = float(roc_auc_score(y_tail, sp)) if len(np.unique(y_tail)) > 1 else 0.0

    # Primary INC Only + Spike Filter (1 MW, $0.50/MWh fee)
    mask = (p50 > 2.0) & (sp < 0.15)
    net = np.where(mask, spread - FEE_PER_MWH, 0.0)
    daily = pd.Series(net).groupby(oof["operating_date"]).sum()
    std = daily.std(ddof=1)
    sharpe = float((daily.mean() / std) * np.sqrt(365.0)) if std > 0 else 0.0
    cum = daily.cumsum()
    dd = float((cum - cum.cummax()).min())
    var95 = float(np.percentile(daily, 5))
    cvar95 = float(daily[daily <= var95].mean()) if (daily <= var95).any() else var95
    win_rate = float((net[mask] > 0).mean()) if mask.any() else 0.0

    return {
        "name": name,
        "n_features": n_features,
        "spread_mae": round(mae, 3),
        "spike_auc": round(auc, 3),
        "active_hours": int(mask.sum()),
        "net_pnl": round(float(net.sum()), 2),
        "return_pct": round(float(net.sum() / STARTING_CAPITAL * 100.0), 2),
        "win_rate": round(win_rate, 3),
        "sharpe_daily": round(sharpe, 2),
        "max_drawdown": round(dd, 2),
        "daily_cvar_95": round(cvar95, 2),
        "worst_hour_pnl": round(float(net.min()), 2),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = pd.read_parquet(FEATURES_PATH).sort_values("interval_start").reset_index(drop=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)
    base_cols = get_feature_columns(df)

    df, wind_cols, gas_cols = _attach_extras(df)
    unique_dates = sorted(df["operating_date"].unique())
    folds = _build_folds(unique_dates, initial_train_days=180, test_days=30)

    variants = {
        "A_baseline": base_cols,
        "B_plus_wind": base_cols + wind_cols,
        "C_plus_gas": base_cols + gas_cols,
        "D_wind_and_gas": base_cols + wind_cols + gas_cols,
    }

    summary: dict = {"folds": len(folds), "fee_per_mwh": FEE_PER_MWH, "variants": {}}
    print(f"\nA/B/C/D Parallel Challenger Test ({len(folds)} walk-forward folds, $100K account, $0.50/MWh fee)\n")
    print(f"  {'Variant':<16} {'Feats':>5} {'MAE':>7} {'AUC':>6} {'Net P&L':>10} {'Ret%':>7} {'WinR':>6} {'Sharpe':>7} {'MaxDD':>10} {'WorstHr':>9}")

    for v_name, v_cols in variants.items():
        res = Parallel(n_jobs=-1)(
            delayed(_run_fold_variant)(i, df, v_cols, tr, te)
            for i, (tr, te) in enumerate(folds, start=1)
        )
        res.sort(key=lambda x: x[0])
        oof = pd.concat([r[1] for r in res], ignore_index=True)
        m = _evaluate_variant(v_name, oof, len(v_cols))
        summary["variants"][v_name] = m
        print(
            f"  {v_name:<16} {m['n_features']:>5} ${m['spread_mae']:>6.2f} {m['spike_auc']:>6.3f} "
            f"${m['net_pnl']:>9,.0f} {m['return_pct']:>6.1f}% {m['win_rate']:>6.3f} "
            f"{m['sharpe_daily']:>7.2f} ${m['max_drawdown']:>9,.0f} ${m['worst_hour_pnl']:>8,.0f}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved ablation results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
