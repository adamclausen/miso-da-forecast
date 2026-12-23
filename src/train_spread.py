"""Train v2 DA-RT Virtual Spread & Spike-Risk models (reuses Phase 2 features).

Targets (strictly from the same leak-free features_hourly.parquet):
  - da_rt_spread:  DA_LMP - RT_LMP (positive = INC wins, negative = DEC wins)
  - is_tail_event: |da_rt_spread| > $100/MWh (binary tail-spike risk classifier)

Simulates a realistic $100,000 paper-trading virtual account with:
  - $0.50/MWh transaction/RSG fee assumption
  - Walk-forward expanding-window CV (180d initial train, 30d test folds)
  - Explicit risk metrics: Sharpe, Max Drawdown, 95% Daily VaR & CVaR, Worst Hour

Outputs:
  - models/spread_p10.joblib, spread_p50.joblib, spread_p90.joblib
  - models/spread_spike_clf.joblib
  - reports/spread_oof.parquet
  - reports/spread_metrics.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from features import get_feature_columns

FEATURES_PATH = Path("data/processed/features_hourly.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

QUANTILES = (0.10, 0.50, 0.90)
TAIL_THRESHOLD = 100.0
STARTING_CAPITAL = 100_000.0
FEE_PER_MWH = 0.50  # Conservative MISO virtual transaction/RSG fee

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


def _run_one_fold(f_idx: int, df: pd.DataFrame, feat_cols: list[str], train_d: list, test_d: list) -> tuple[int, pd.DataFrame]:
    tr_mask = df["operating_date"].isin(train_d)
    te_mask = df["operating_date"].isin(test_d)

    X_tr, X_te = df.loc[tr_mask, feat_cols], df.loc[te_mask, feat_cols]
    y_tr = df.loc[tr_mask, "da_rt_spread"]
    tail_tr = (y_tr.abs() > TAIL_THRESHOLD).astype(int)

    out = df.loc[
        te_mask,
        ["interval_start", "operating_date", "est_he", "da_lmp", "rt_lmp", "da_rt_spread"],
    ].copy()
    out["fold"] = f_idx

    raw_q = {}
    for q in QUANTILES:
        ql = f"p{int(q * 100)}"
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, **HGB_REG_PARAMS)
        m.fit(X_tr, y_tr)
        raw_q[ql] = m.predict(X_te)

    arr = np.sort(np.column_stack([raw_q["p10"], raw_q["p50"], raw_q["p90"]]), axis=1)
    out["spread_p10"] = arr[:, 0]
    out["spread_p50"] = arr[:, 1]
    out["spread_p90"] = arr[:, 2]

    if tail_tr.nunique() > 1:
        clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
        clf.fit(X_tr, tail_tr)
        out["spike_prob"] = clf.predict_proba(X_te)[:, 1]
    else:
        out["spike_prob"] = float(tail_tr.mean())
    return f_idx, out


def _eval_strategy(df: pd.DataFrame, mw_series: pd.Series, name: str) -> dict:
    """Compute realistic fee-adjusted P&L and risk metrics on a $100K account."""
    spread = df["da_rt_spread"].to_numpy(dtype=float)
    mw = mw_series.to_numpy(dtype=float)
    gross = mw * spread
    fees = np.abs(mw) * FEE_PER_MWH
    net = gross - fees

    active = mw != 0
    win_rate = float((net[active] > 0).mean()) if active.any() else 0.0

    tmp = pd.DataFrame({"operating_date": df["operating_date"], "net": net})
    daily = tmp.groupby("operating_date", sort=True)["net"].sum()
    cum = daily.cumsum()
    equity = STARTING_CAPITAL + cum
    dd = equity - equity.cummax()

    std = daily.std(ddof=1)
    sharpe = float((daily.mean() / std) * np.sqrt(365.0)) if std > 0 else 0.0
    var95 = float(np.percentile(daily, 5))
    cvar95 = float(daily[daily <= var95].mean()) if (daily <= var95).any() else var95

    return {
        "name": name,
        "active_hours": int(active.sum()),
        "total_mwh": round(float(np.abs(mw).sum()), 1),
        "gross_pnl": round(float(gross.sum()), 2),
        "total_fees": round(float(fees.sum()), 2),
        "net_pnl": round(float(net.sum()), 2),
        "ending_equity": round(float(STARTING_CAPITAL + net.sum()), 2),
        "return_pct": round(float((net.sum() / STARTING_CAPITAL) * 100.0), 2),
        "win_rate": round(win_rate, 3),
        "sharpe_daily": round(sharpe, 2),
        "max_drawdown": round(float(dd.min()), 2),
        "daily_var_95": round(var95, 2),
        "daily_cvar_95": round(cvar95, 2),
        "worst_hour_pnl": round(float(net.min()), 2),
    }


def train_spread_models(
    features_path: Path = FEATURES_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    initial_train_days: int = 180,
    test_days: int = 30,
    n_jobs: int = -1,
) -> dict:
    df = pd.read_parquet(features_path).sort_values("interval_start").reset_index(drop=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)

    feat_cols = get_feature_columns(df)
    unique_dates = sorted(df["operating_date"].unique())
    folds = _build_folds(unique_dates, initial_train_days, test_days)
    logger.info("Spread v2 | rows=%d | days=%d | features=%d | folds=%d", len(df), len(unique_dates), len(feat_cols), len(folds))

    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_one_fold)(i, df, feat_cols, tr, te)
        for i, (tr, te) in enumerate(folds, start=1)
    )
    results.sort(key=lambda x: x[0])
    oof = pd.concat([r[1] for r in results], ignore_index=True)

    reports_dir.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(reports_dir / "spread_oof.parquet", index=False)

    # Quality metrics
    mae_spread = float(np.mean(np.abs(oof["da_rt_spread"] - oof["spread_p50"])))
    cov80 = float(np.mean((oof["da_rt_spread"] >= oof["spread_p10"]) & (oof["da_rt_spread"] <= oof["spread_p90"])))
    dir_acc = float(np.mean(np.sign(oof["spread_p50"]) == np.sign(oof["da_rt_spread"])))

    # Paper trading strategies on $100K account
    p50 = oof["spread_p50"]
    width = (oof["spread_p90"] - oof["spread_p10"]).clip(lower=1.0)
    sp = oof["spike_prob"]

    # 1. Benchmark: Always INC 1 MW flat
    mw_always_inc = pd.Series(1.0, index=oof.index)

    # 2. Spread P50 directional (1 MW flat, $2 deadband)
    mw_p50_flat = pd.Series(np.where(p50 > 2.0, 1.0, np.where(p50 < -2.0, -1.0, 0.0)), index=oof.index)

    # 3. INC-only filtered (avoid negative-edge & high spike-risk hours)
    mw_inc_filt = pd.Series(np.where((p50 > 2.0) & (sp < 0.15), 1.0, 0.0), index=oof.index)

    # 4. Risk-sized INC/DEC (scale 1..3 MW inversely with uncertainty width, skip spike_prob >= 0.15)
    raw_size = (20.0 / width).clip(lower=0.5, upper=3.0)
    mw_risk_sized = pd.Series(
        np.where((p50 > 3.0) & (sp < 0.15), raw_size, np.where((p50 < -3.0) & (sp < 0.15), -raw_size, 0.0)),
        index=oof.index,
    )

    strategies = {
        "always_inc_1mw": _eval_strategy(oof, mw_always_inc, "Always INC (1 MW flat)"),
        "spread_p50_1mw": _eval_strategy(oof, mw_p50_flat, "Spread P50 INC/DEC (1 MW)"),
        "inc_filtered_1mw": _eval_strategy(oof, mw_inc_filt, "INC Only + Spike Filter (1 MW)"),
        "risk_sized_inc_dec": _eval_strategy(oof, mw_risk_sized, "Risk-Sized INC/DEC (0.5-3 MW)"),
    }

    metrics = {
        "starting_capital": STARTING_CAPITAL,
        "fee_per_mwh": FEE_PER_MWH,
        "tail_threshold": TAIL_THRESHOLD,
        "oof_rows": int(len(oof)),
        "days": int(oof["operating_date"].nunique()),
        "start_date": str(oof["operating_date"].min()),
        "end_date": str(oof["operating_date"].max()),
        "spread_mae": round(mae_spread, 3),
        "spread_cov80": round(cov80, 3),
        "direction_acc": round(dir_acc, 3),
        "strategies": strategies,
    }
    (reports_dir / "spread_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # Fit final production models on all rows
    models_dir.mkdir(parents=True, exist_ok=True)
    X_all = df[feat_cols]
    y_all = df["da_rt_spread"]
    for q in QUANTILES:
        ql = f"p{int(q * 100)}"
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, **HGB_REG_PARAMS)
        m.fit(X_all, y_all)
        joblib.dump(m, models_dir / f"spread_{ql}.joblib")

    tail_all = (y_all.abs() > TAIL_THRESHOLD).astype(int)
    clf_all = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
    clf_all.fit(X_all, tail_all)
    joblib.dump(clf_all, models_dir / "spread_spike_clf.joblib")

    print(f"\nDA-RT Virtual Spread v2 ({len(oof):,} hrs, {metrics['days']} days: {metrics['start_date']} -> {metrics['end_date']})")
    print(f"Spread MAE: ${mae_spread:.2f}/MWh | 80% Cov: {cov80:.3f} | Direction Acc: {dir_acc:.3f}")
    print(f"Account: ${STARTING_CAPITAL:,.0f} | Fee: ${FEE_PER_MWH:.2f}/MWh\n")
    print(f"  {'Strategy':<31} {'Net P&L':>10} {'Ret%':>7} {'WinR':>6} {'Sharpe':>7} {'MaxDD':>10} {'CVaR95':>9} {'WorstHr':>9}")
    for k, s in strategies.items():
        print(
            f"  {s['name']:<31} ${s['net_pnl']:>9,.0f} {s['return_pct']:>6.1f}% {s['win_rate']:>6.3f} "
            f"{s['sharpe_daily']:>7.2f} ${s['max_drawdown']:>9,.0f} ${s['daily_cvar_95']:>8,.0f} ${s['worst_hour_pnl']:>8,.0f}"
        )
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train DA-RT virtual spread & spike-risk models.")
    parser.add_argument("--initial-train-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    train_spread_models(initial_train_days=args.initial_train_days, test_days=args.test_days, n_jobs=args.n_jobs)
