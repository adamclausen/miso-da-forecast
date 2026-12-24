"""Isolated Research Lab experiment: GFS vs. ECMWF Weather Forecast Disagreement.

Tests whether |GFS - ECMWF| forecast spread at Minneapolis (KMSP) improves
our $144,488 Ensemble (AD · Vol-Sized) champion across 540 OOS days under
Dynamic Vol-Fee ($0.50-$5.00/MWh):
  1. Diagnostics: correlation & mean spread on spike (|DA-RT|>$100) vs normal hours
  2. Overlay rules (zero retrain): skip or halve size on extreme forecast disagreement
  3. True ML test (18-fold walk-forward): add 4 compact spread features to A & D

Writes ONLY to `reports/experiments/wx_spread.json` (zero production impact).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from experiment_two_sided_spike import _dynamic_fee_and_vol, _score
from features import get_feature_columns
from shadow_challenger import (
    FEATURES_PATH,
    HGB_CLF_PARAMS,
    HGB_REG_PARAMS,
    REPORTS_DIR,
    TAIL_THRESHOLD,
    _attach_solar_outages,
)

logger = logging.getLogger(__name__)
EXP_DIR = REPORTS_DIR / "experiments"
WX_PATH = Path("data/raw/weather/kmsp_wx_spread.parquet")


def _fit_fold_with_wx(
    df: pd.DataFrame, te_dates: set, tr_end, a_cols: list[str], d_cols: list[str]
) -> pd.DataFrame:
    tr = df[df["operating_date"] < tr_end]
    te = df[df["operating_date"].isin(te_dates)].copy()
    y_tr = tr["da_rt_spread"].to_numpy(dtype=float)
    tail_tr = (np.abs(y_tr) > TAIL_THRESHOLD).astype(int)

    reg_a = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[a_cols], y_tr)
    clf_a = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[a_cols], tail_tr)
    reg_d = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[d_cols], y_tr)
    clf_d = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], tail_tr)

    out = te[["operating_date", "est_he"]].copy()
    out["p50_wx"] = 0.5 * (reg_a.predict(te[a_cols]) + reg_d.predict(te[d_cols]))
    out["sp_wx"] = 0.5 * (clf_a.predict_proba(te[a_cols])[:, 1] + clf_d.predict_proba(te[d_cols])[:, 1])
    return out


def main() -> None:
    oof_ens = pd.read_parquet(REPORTS_DIR / "spread_oof_ens.parquet")
    oof_ens["operating_date"] = oof_ens["operating_date"].astype(str)
    if "fold" not in oof_ens.columns:
        ref = pd.read_parquet(REPORTS_DIR / "spread_oof.parquet")[["operating_date", "est_he", "fold"]].copy()
        ref["operating_date"] = ref["operating_date"].astype(str)
        oof_ens = oof_ens.merge(ref, on=["operating_date", "est_he"], how="left")

    df = pd.read_parquet(FEATURES_PATH)
    df = df[df["da_rt_spread"].notna()].copy()
    df["operating_date"] = df["operating_date"].astype(str)
    a_base = [c for c in get_feature_columns(df) if c in df.columns]
    df["interval_start_utc"] = pd.to_datetime(df["interval_start"], utc=True)

    wx = pd.read_parquet(WX_PATH).sort_values("interval_start_utc")
    wx["wx_temp_spread_24m"] = wx["wx_temp_spread"].rolling(24, min_periods=1).mean()
    wx["wx_wind_spread_24m"] = wx["wx_wind_spread"].rolling(24, min_periods=1).mean()
    wx_cols = ["wx_temp_spread", "wx_wind_spread", "wx_temp_spread_24m", "wx_wind_spread_24m"]

    df = df.merge(wx[["interval_start_utc"] + wx_cols], on="interval_start_utc", how="left")
    df, extra_cols = _attach_solar_outages(df)
    d_base = a_base + extra_cols

    a_wx = a_base + wx_cols
    d_wx = d_base + wx_cols

    # Merge wx features into OOF for overlay & diagnostics
    m = oof_ens.merge(
        df[["operating_date", "est_he"] + wx_cols].drop_duplicates(["operating_date", "est_he"]),
        on=["operating_date", "est_he"],
        how="left",
    ).sort_values(["operating_date", "est_he"]).reset_index(drop=True)

    # Diagnostics
    is_spk = np.abs(m["da_rt_spread"].to_numpy(dtype=float)) > TAIL_THRESHOLD
    t_spk = float(m.loc[is_spk, "wx_temp_spread"].mean())
    t_nrm = float(m.loc[~is_spk, "wx_temp_spread"].mean())
    w_spk = float(m.loc[is_spk, "wx_wind_spread"].mean())
    w_nrm = float(m.loc[~is_spk, "wx_wind_spread"].mean())
    print(f"DIAG | Spike hrs={is_spk.sum()} | Temp spread: spike={t_spk:.2f} vs normal={t_nrm:.2f} | Wind spread: spike={w_spk:.2f} vs normal={w_nrm:.2f}")

    # 18-fold walk-forward ML test with wx spread features
    folds = [(fid, set(g["operating_date"].unique()), min(g["operating_date"].unique())) for fid, g in m.groupby("fold", sort=True)]
    parts = Parallel(n_jobs=4)(delayed(_fit_fold_with_wx)(df, te_d, tr_e, a_wx, d_wx) for _, te_d, tr_e in folds)
    m = m.merge(pd.concat(parts, ignore_index=True), on=["operating_date", "est_he"], how="left")

    auc_base = float(roc_auc_score(is_spk.astype(int), m["spike_prob"]))
    auc_wx = float(roc_auc_score(is_spk.astype(int), m["sp_wx"]))
    print(f"OOS Spike AUC | Base: {auc_base:.3f} | +WxSpread: {auc_wx:.3f}")

    _, fee, vol_mult = _dynamic_fee_and_vol(m)
    p50 = m["spread_p50"].to_numpy(dtype=float)
    sp = m["spike_prob"].to_numpy(dtype=float)
    base_mw = np.where((p50 > 2.0) & (sp < 0.15), 1.0, np.where((p50 < -5.0) & (sp < 0.15), -1.0, 0.0))

    p50_w = m["p50_wx"].to_numpy(dtype=float)
    sp_w = m["sp_wx"].to_numpy(dtype=float)
    ml_wx_mw = np.where((p50_w > 2.0) & (sp_w < 0.15), 1.0, np.where((p50_w < -5.0) & (sp_w < 0.15), -1.0, 0.0))

    t95 = float(m["wx_temp_spread"].quantile(0.95))
    w95 = float(m["wx_wind_spread"].quantile(0.95))
    t_arr = m["wx_temp_spread"].to_numpy(dtype=float)
    w_arr = m["wx_wind_spread"].to_numpy(dtype=float)

    variants = [
        ("Champion: Ensemble (AD · Vol-Sized)", base_mw),
        ("Overlay: Halve if temp_spread>p95", np.where(t_arr > t95, 0.5 * base_mw, base_mw)),
        ("Overlay: Halve if wind_spread>p95", np.where(w_arr > w95, 0.5 * base_mw, base_mw)),
        ("Overlay: Skip if temp_spread>p95", np.where(t_arr > t95, 0.0, base_mw)),
        ("ML Retrain: AD + 4 WxSpread cols", ml_wx_mw),
    ]

    results = [_score(lbl, m, mw, vol_mult, fee) for lbl, mw in variants]
    champ = results[0]
    for r in results:
        print(
            f"{r['name']:<38} | Net: ${r['net_pnl']:+8,.0f} | Sh: {r['sharpe']:.2f} | "
            f"DD: ${r['max_dd']:+7,.0f} | exJan26: ${r['ex_jan26']:+7,.0f} | exSep17: ${r['ex_sep17']:+7,.0f} | WR: {r['win_rate']:.1f}%"
        )

    best = max(results[1:], key=lambda x: (x["sharpe"], x["net_pnl"]))
    promoted = (best["net_pnl"] > champ["net_pnl"]) and (best["sharpe"] > champ["sharpe"]) and (best["ex_jan26"] >= champ["ex_jan26"])

    summary = {
        "name": f"GFS vs ECMWF Weather Spread — Best: {best['name']}",
        "status": "candidate" if promoted else "rejected",
        "net_pnl": best["net_pnl"],
        "sharpe": best["sharpe"],
        "max_dd": best["max_dd"],
        "notes": (
            f"Spike hrs temp_spread={t_spk:.2f} vs normal={t_nrm:.2f}, wind_spread={w_spk:.2f} vs normal={w_nrm:.2f}. "
            f"AUC base={auc_base:.3f} vs +WxSpread={auc_wx:.3f}. "
            f"vs Champion ${champ['net_pnl']:+,.0f} (Sharpe {champ['sharpe']:.2f}, DD ${champ['max_dd']:+,.0f}, exJan26 ${champ['ex_jan26']:+,.0f})."
        ),
        "variants": results,
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "wx_spread.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved -> reports/experiments/wx_spread.json (status={summary['status']})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
