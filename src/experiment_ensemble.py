"""Test domain features (net load, wind-model disagreement, implied heat rate)
and ensemble spike-risk filters (mean & max across A_baseline, B_wind, C_gas).

Strictly leak-free: all wind forecasts <= cutoff_utc, all gas <= D-2.
Evaluates on the exact same 18 expanding walk-forward folds ($100K, $0.50/MWh fee).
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
OUT_JSON = Path("reports/ensemble_ablation.json")

TAIL_THRESHOLD = 100.0
STARTING_CAPITAL = 100_000.0
FEE_PER_MWH = 0.50

HGB_REG_PARAMS = dict(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
    l2_regularization=10.0, max_features=0.8, random_state=42,
)
HGB_CLF_PARAMS = dict(
    max_iter=250, learning_rate=0.05, max_leaf_nodes=25, min_samples_leaf=50,
    l2_regularization=10.0, max_features=0.8, random_state=42,
)

logger = logging.getLogger(__name__)


def _build_folds(unique_dates: list, initial_train_days: int = 180, test_days: int = 30) -> list[tuple[list, list]]:
    folds = []
    idx = initial_train_days
    while idx < len(unique_dates):
        tr, te = unique_dates[:idx], unique_dates[idx : idx + test_days]
        if len(te) < 5:
            break
        folds.append((tr, te))
        idx += test_days
    return folds


def _attach_domain_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    out = df.copy()

    # MISO wind forecast (<= cutoff_utc)
    wf = pd.read_parquet(WIND_PATH)
    wf["Interval Start"] = pd.to_datetime(wf["Interval Start"], utc=True)
    wf["Publish Time"] = pd.to_datetime(wf["Publish Time"], utc=True)
    m = out[["interval_start", "cutoff_utc"]].rename(columns={"interval_start": "Interval Start"}).merge(
        wf[["Interval Start", "Publish Time", "North", "Central", "MISO"]], on="Interval Start", how="left"
    )
    m = m[m["Publish Time"] <= m["cutoff_utc"]].sort_values(["Interval Start", "Publish Time"]).drop_duplicates("Interval Start", keep="last")
    m = m.rename(columns={"Interval Start": "interval_start", "North": "wf_north_mw", "Central": "wf_central_mw", "MISO": "wf_miso_mw"})
    out = out.merge(m[["interval_start", "wf_north_mw", "wf_central_mw", "wf_miso_mw"]], on="interval_start", how="left")

    # Domain wind / net-load features
    out["wf_north_share"] = out["wf_north_mw"] / out["wf_miso_mw"].replace(0, np.nan)
    out["wf_north_ramp_1h"] = out["wf_north_mw"].diff(1)
    out["wf_north_diff_24h"] = out["wf_north_mw"].diff(24)
    out["net_load_lrz1"] = out["lf_lrz1_mtlf"] - out["wf_north_mw"]
    out["net_load_miso"] = out["lf_miso_mtlf"] - out["wf_miso_mw"]
    out["net_load_lrz1_ramp_1h"] = out["net_load_lrz1"].diff(1)
    out["net_load_lrz1_diff_24h"] = out["net_load_lrz1"].diff(24)
    # Proxy disagreement between MISO wind forecast (scaled) and Open-Meteo station power proxy
    scale = out["wf_north_mw"].median() / max(out["wind_corridor_power_mean"].median(), 1e-6)
    out["wind_forecast_disagreement"] = out["wf_north_mw"] - (out["wind_corridor_power_mean"] * scale)

    wind_cols = [
        "wf_north_mw", "wf_miso_mw", "wf_north_share", "wf_north_ramp_1h", "wf_north_diff_24h",
        "net_load_lrz1", "net_load_miso", "net_load_lrz1_ramp_1h", "net_load_lrz1_diff_24h",
        "wind_forecast_disagreement",
    ]

    # Henry Hub daily gas (<= D-2)
    gas = pd.read_parquet(GAS_PATH)
    gas["gas_date"] = pd.to_datetime(gas["gas_date"])
    gas = gas.set_index("gas_date").sort_index()
    full_days = pd.date_range(gas.index.min(), pd.Timestamp(out["operating_date"].max()), freq="D")
    gd = gas.reindex(full_days).ffill()
    gd["hh_gas_diff_7d"] = gd["hh_price"].diff(7)
    gd["hh_gas_roll_std_14d"] = gd["hh_price"].rolling(14, min_periods=5).std()
    gd.index = gd.index.date

    d_m2 = out["operating_date"].apply(lambda d: d - timedelta(days=2))
    out["hh_gas_price"] = d_m2.map(gd["hh_price"])
    out["hh_gas_diff_7d"] = d_m2.map(gd["hh_gas_diff_7d"])
    out["hh_gas_roll_std_14d"] = d_m2.map(gd["hh_gas_roll_std_14d"])
    # Implied market heat rate (MMBtu/MWh) using strictly lagged DA energy!
    out["implied_heat_rate_lag24"] = out["da_energy_lag_24h"] / out["hh_gas_price"].replace(0, np.nan)
    out["gas_x_net_load"] = out["hh_gas_price"] * out["net_load_lrz1"] / 1000.0

    gas_cols = ["hh_gas_price", "hh_gas_diff_7d", "hh_gas_roll_std_14d", "implied_heat_rate_lag24"]
    combo_cols = ["gas_x_net_load"]
    return out, wind_cols, gas_cols, combo_cols


def _run_fold_all(f_idx: int, df: pd.DataFrame, col_map: dict[str, list[str]], train_d: list, test_d: list) -> tuple[int, pd.DataFrame]:
    tr_mask = df["operating_date"].isin(train_d)
    te_mask = df["operating_date"].isin(test_d)
    y_tr = df.loc[tr_mask, "da_rt_spread"]
    tail_tr = (y_tr.abs() > TAIL_THRESHOLD).astype(int)

    out = df.loc[te_mask, ["interval_start", "operating_date", "da_rt_spread"]].copy()
    for name, cols in col_map.items():
        X_tr, X_te = df.loc[tr_mask, cols], df.loc[te_mask, cols]
        reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS)
        reg.fit(X_tr, y_tr)
        out[f"p50_{name}"] = reg.predict(X_te)

        if tail_tr.nunique() > 1:
            clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
            clf.fit(X_tr, tail_tr)
            out[f"sp_{name}"] = clf.predict_proba(X_te)[:, 1]
        else:
            out[f"sp_{name}"] = float(tail_tr.mean())
    return f_idx, out


def _eval(label: str, spread: np.ndarray, p50: np.ndarray, sp: np.ndarray, dates: pd.Series, max_sp: float = 0.15, min_edge: float = 2.0) -> dict:
    y_tail = (np.abs(spread) > TAIL_THRESHOLD).astype(int)
    auc = float(roc_auc_score(y_tail, sp))
    mae = float(np.mean(np.abs(spread - p50)))

    mask = (p50 > min_edge) & (sp < max_sp)
    net = np.where(mask, spread - FEE_PER_MWH, 0.0)
    daily = pd.Series(net).groupby(dates.values).sum()
    std = daily.std(ddof=1)
    sharpe = float((daily.mean() / std) * np.sqrt(365.0)) if std > 0 else 0.0
    cum = daily.cumsum()
    dd = float((cum - cum.cummax()).min())
    var95 = float(np.percentile(daily, 5))
    cvar95 = float(daily[daily <= var95].mean()) if (daily <= var95).any() else var95
    win_r = float((net[mask] > 0).mean()) if mask.any() else 0.0

    return {
        "label": label,
        "mae": round(mae, 3),
        "auc": round(auc, 3),
        "active_hrs": int(mask.sum()),
        "net_pnl": round(float(net.sum()), 2),
        "ret_pct": round(float(net.sum() / STARTING_CAPITAL * 100.0), 2),
        "win_rate": round(win_r, 3),
        "sharpe": round(sharpe, 2),
        "max_dd": round(dd, 2),
        "cvar95": round(cvar95, 2),
        "worst_hr": round(float(net.min()), 2),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = pd.read_parquet(FEATURES_PATH).sort_values("interval_start").reset_index(drop=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)
    base_cols = get_feature_columns(df)
    df, wind_cols, gas_cols, combo_cols = _attach_domain_features(df)

    col_map = {
        "A": base_cols,
        "B": base_cols + wind_cols,
        "C": base_cols + gas_cols,
        "D": base_cols + wind_cols + gas_cols + combo_cols,
    }
    folds = _build_folds(sorted(df["operating_date"].unique()), 180, 30)
    logger.info("Running domain-feature + ensemble test across %d folds...", len(folds))

    res = Parallel(n_jobs=-1)(delayed(_run_fold_all)(i, df, col_map, tr, te) for i, (tr, te) in enumerate(folds, start=1))
    res.sort(key=lambda x: x[0])
    oof = pd.concat([r[1] for r in res], ignore_index=True)

    spread = oof["da_rt_spread"].to_numpy(dtype=float)
    dates = oof["operating_date"]

    # Ensemble blends across A, B (net-load + wind), C (gas + heat rate)
    p50_avg = (oof["p50_A"] + oof["p50_B"] + oof["p50_C"]) / 3.0
    p50_all = (oof["p50_A"] + oof["p50_B"] + oof["p50_C"] + oof["p50_D"]) / 4.0
    sp_avg = (oof["sp_A"] + oof["sp_B"] + oof["sp_C"]) / 3.0
    sp_max = np.maximum.reduce([oof["sp_A"].to_numpy(), oof["sp_B"].to_numpy(), oof["sp_C"].to_numpy()])
    sp_max_all = np.maximum.reduce([oof["sp_A"].to_numpy(), oof["sp_B"].to_numpy(), oof["sp_C"].to_numpy(), oof["sp_D"].to_numpy()])

    tests = [
        _eval("A_baseline (solo)", spread, oof["p50_A"].to_numpy(), oof["sp_A"].to_numpy(), dates),
        _eval("B_wind_netload (solo)", spread, oof["p50_B"].to_numpy(), oof["sp_B"].to_numpy(), dates),
        _eval("C_gas_heatrate (solo)", spread, oof["p50_C"].to_numpy(), oof["sp_C"].to_numpy(), dates),
        _eval("D_all_features (solo)", spread, oof["p50_D"].to_numpy(), oof["sp_D"].to_numpy(), dates),
        _eval("ENS_ABC_avg_risk", spread, p50_avg.to_numpy(), sp_avg.to_numpy(), dates),
        _eval("ENS_ABC_max_veto", spread, p50_avg.to_numpy(), sp_max, dates),
        _eval("ENS_ABCD_max_veto", spread, p50_all.to_numpy(), sp_max_all, dates),
        _eval("ENS_A_p50 + ABC_max_veto", spread, oof["p50_A"].to_numpy(), sp_max, dates),
    ]

    print(f"\nDomain Features + Ensemble Spike Filter ({len(oof):,} OOF hrs, $100K, $0.50/MWh fee)\n")
    print(f"  {'Model':<26} {'MAE':>6} {'AUC':>6} {'Hrs':>6} {'Net P&L':>10} {'Ret%':>6} {'WinR':>6} {'Sharpe':>7} {'MaxDD':>9} {'WorstHr':>9}")
    for t in tests:
        print(
            f"  {t['label']:<26} ${t['mae']:>5.2f} {t['auc']:>6.3f} {t['active_hrs']:>6,} "
            f"${t['net_pnl']:>9,.0f} {t['ret_pct']:>5.1f}% {t['win_rate']:>6.3f} "
            f"{t['sharpe']:>7.2f} ${t['max_dd']:>8,.0f} ${t['worst_hr']:>8,.0f}"
        )

    OUT_JSON.write_text(json.dumps(tests, indent=2) + "\n")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
