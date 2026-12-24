"""Offline 540-day walk-forward ablation for the upgraded Hybrid Ensemble.

Tests:
  1. Model families:
       - A_hgb (base 86 features, HGB)
       - D_hgb (base + solar + outages 97 features, HGB)
       - D_hgb_rec180 (D with exponential recency decay half_life=180d)
       - D_hgb_rec365 (D with exponential recency decay half_life=365d)
       - R_ridge (L2 linear econometric model on scaled key physical features)
  2. Blends (balanced P&L + smoothness):
       - Old ENS_ABCD (reference)
       - AD_50_50 (A + D)
       - AD_30_70 (30% A + 70% D)
       - HYBRID_ADR (30% A + 50% D + 20% Ridge)
       - HYBRID_ADR_rec (30% A + 50% D_rec365 + 20% Ridge)
  3. Directional spike models & weather-stress rules:
       - Separate P(RT-DA > $100) scarcity vs P(DA-RT > $100) fear classifiers
       - Check weather-stress days (extreme temp / high wind / high outage)
       - Always report BOTH full 540-day metrics AND ex-Sep-17 (top-1 outlier removed)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from features import get_feature_columns
from shadow_challenger import (
    FEATURES_PATH,
    HGB_CLF_PARAMS,
    HGB_REG_PARAMS,
    REPORTS_DIR,
    TAIL_THRESHOLD,
    _attach_solar_outages,
)

FEE_PER_MWH = 0.50
logger = logging.getLogger(__name__)


def _select_ridge_cols(df: pd.DataFrame, all_cols: list[str]) -> list[str]:
    keep_keys = (
        "da_lmp_lag_24h", "da_lmp_lag_48h", "da_lmp_lag_168h",
        "rt_lmp_lag_48h", "da_rt_spread_lag_48h", "da_rt_spread_roll_168h",
        "lf_lrz1", "lf_miso", "wf_", "sf_", "out_", "temp", "wind", "cdd", "hdd",
        "hour_sin", "hour_cos", "dow_", "is_weekend", "month_",
    )
    cols = [c for c in all_cols if c in df.columns and any(k in c for k in keep_keys)]
    return sorted(set(cols))


def _exp_weights(dates: pd.Series, end_date, half_life_days: float) -> np.ndarray:
    d_dt = pd.to_datetime(dates)
    age = (pd.Timestamp(end_date) - d_dt).dt.days.clip(lower=0).to_numpy(dtype=float)
    return np.power(0.5, age / half_life_days)


def _fit_fold(df: pd.DataFrame, fold_id: int, te_dates: set, tr_end, d_cols: list[str], r_cols: list[str]) -> pd.DataFrame:
    tr = df[df["operating_date"] < tr_end]
    te = df[df["operating_date"].isin(te_dates)].copy()
    y_tr = tr["da_rt_spread"].to_numpy(dtype=float)
    tail_abs = (np.abs(y_tr) > TAIL_THRESHOLD).astype(int)
    tail_scarc = (y_tr < -TAIL_THRESHOLD).astype(int)  # RT >> DA (hurts INC, helps DEC)
    tail_fear = (y_tr > TAIL_THRESHOLD).astype(int)    # DA >> RT (hurts DEC, helps INC)

    w180 = _exp_weights(tr["operating_date"], tr_end, 180.0)
    w365 = _exp_weights(tr["operating_date"], tr_end, 365.0)

    out = te[["interval_start", "operating_date", "est_he", "da_lmp", "rt_lmp", "da_rt_spread", "fold"]].copy()

    # D uniform
    reg_d = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[d_cols], y_tr)
    clf_d = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], tail_abs)
    out["d_p50"] = reg_d.predict(te[d_cols])
    out["d_sp"] = clf_d.predict_proba(te[d_cols])[:, 1]

    # D recency 180d & 365d
    for tag, w in [("d180", w180), ("d365", w365)]:
        rr = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[d_cols], y_tr, sample_weight=w)
        cc = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], tail_abs, sample_weight=w)
        out[f"{tag}_p50"] = rr.predict(te[d_cols])
        out[f"{tag}_sp"] = cc.predict_proba(te[d_cols])[:, 1]

    # Directional spike classifiers on D features
    clf_sc = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], tail_scarc)
    clf_fr = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], tail_fear)
    out["sp_scarc"] = clf_sc.predict_proba(te[d_cols])[:, 1]
    out["sp_fear"] = clf_fr.predict_proba(te[d_cols])[:, 1]

    # Ridge linear econometric model (winsorize training target to +/-150 so outliers don't blow up linear weights)
    y_clip = np.clip(y_tr, -150.0, 150.0)
    ridge = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
        ("reg", Ridge(alpha=500.0)),
    ]).fit(tr[r_cols], y_clip)
    out["r_p50"] = np.clip(ridge.predict(te[r_cols]), -60.0, 60.0)

    # Logistic spike classifier (genuinely different classifier family)
    lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
        ("clf", LogisticRegression(C=0.05, max_iter=500)),
    ]).fit(tr[r_cols], tail_abs)
    out["r_sp"] = lr.predict_proba(te[r_cols])[:, 1]

    # Keep weather/outage indicators for stress-day rule testing
    for c in ["temp_msp_c", "wind_corridor_speed100_mean", "out_north_forced", "wf_north_mw", "lf_lrz1_mtlf"]:
        if c in te.columns:
            out[c] = te[c].to_numpy(dtype=float)
    return out


def _eval(name: str, df: pd.DataFrame, mw: np.ndarray, p50: np.ndarray, sp: np.ndarray) -> dict:
    dart = df["da_rt_spread"].to_numpy(dtype=float)
    pnl = mw * dart - np.abs(mw) * FEE_PER_MWH
    daily = pd.Series(pnl).groupby(df["operating_date"].values).sum()
    sharpe = float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() > 0 else 0.0
    eq = daily.cumsum()
    mdd = float((eq - eq.cummax()).min())
    calmar = float(pnl.sum() / abs(mdd)) if mdd < 0 else 0.0
    active = mw != 0
    win = float((pnl[active] > 0).mean()) if active.any() else 0.0
    mae = float(mean_absolute_error(dart, p50))
    auc = float(roc_auc_score((np.abs(dart) > TAIL_THRESHOLD).astype(int), sp))
    # ex-top-1 worst market blowout hour (Sep 17 2026)
    mask_ex = df["operating_date"].astype(str).to_numpy() != "2026-09-17"
    pnl_ex = float(pnl[mask_ex].sum())
    return {
        "name": name,
        "net_pnl": round(float(pnl.sum()), 0),
        "net_ex_sep17": round(pnl_ex, 0),
        "sharpe": round(sharpe, 2),
        "max_dd": round(mdd, 0),
        "calmar": round(calmar, 2),
        "win_rate": round(win * 100, 1),
        "active_hrs": int(active.sum()),
        "dec_hrs": int((mw < 0).sum()),
        "mae": round(mae, 2),
        "auc": round(auc, 3),
        "worst_hr": round(float(pnl.min()), 0),
    }


def _active_rule(p50: np.ndarray, sp: np.ndarray, inc_thr: float = 2.0, dec_thr: float = -5.0, sp_cap: float = 0.15) -> np.ndarray:
    return np.where((p50 > inc_thr) & (sp < sp_cap), 1.0,
                    np.where((p50 < dec_thr) & (sp < sp_cap), -1.0, 0.0))


def main() -> None:
    oof_a = pd.read_parquet(REPORTS_DIR / "spread_oof.parquet")
    oof_a["interval_start"] = pd.to_datetime(oof_a["interval_start"], utc=True)
    oof_ens = pd.read_parquet(REPORTS_DIR / "spread_oof_ens.parquet")
    oof_ens["interval_start"] = pd.to_datetime(oof_ens["interval_start"], utc=True)

    df = pd.read_parquet(FEATURES_PATH).sort_values("interval_start").reset_index(drop=True)
    df["interval_start"] = pd.to_datetime(df["interval_start"], utc=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)
    base_cols = get_feature_columns(df)
    df, so_cols = _attach_solar_outages(df)
    d_cols = base_cols + so_cols
    r_cols = _select_ridge_cols(df, d_cols)
    logger.info("d_cols=%d, ridge_cols=%d", len(d_cols), len(r_cols))

    fold_map = oof_a[["interval_start", "fold"]].drop_duplicates("interval_start")
    df = df.merge(fold_map, on="interval_start", how="left")
    folds = sorted(int(f) for f in oof_a["fold"].unique())
    tasks = []
    for f in folds:
        te_dates = set(oof_a.loc[oof_a["fold"] == f, "operating_date"].unique())
        tasks.append((f, te_dates, min(te_dates)))

    parts = Parallel(n_jobs=-1)(delayed(_fit_fold)(df, f, td, te, d_cols, r_cols) for f, td, te in tasks)
    res = pd.concat(parts, ignore_index=True)

    m = oof_a[["interval_start", "spread_p50", "spike_prob"]].rename(columns={"spread_p50": "a_p50", "spike_prob": "a_sp"}).merge(
        oof_ens[["interval_start", "spread_p50", "spike_prob"]].rename(columns={"spread_p50": "old_ens_p50", "spike_prob": "old_ens_sp"}),
        on="interval_start",
    ).merge(res, on="interval_start")

    rows = []
    candidates = [
        ("Old ENS_ABCD (current)", m["old_ens_p50"], m["old_ens_sp"]),
        ("Model A (base HGB)", m["a_p50"], m["a_sp"]),
        ("Model D (solar+out HGB)", m["d_p50"], m["d_sp"]),
        ("Model D recency 180d", m["d180_p50"], m["d180_sp"]),
        ("Model D recency 365d", m["d365_p50"], m["d365_sp"]),
        ("Ridge + LogReg (linear)", m["r_p50"], m["r_sp"]),
        ("AD 50/50 (A+D)", 0.50*m["a_p50"] + 0.50*m["d_p50"], 0.50*m["a_sp"] + 0.50*m["d_sp"]),
        ("AD 30/70 (A+D)", 0.30*m["a_p50"] + 0.70*m["d_p50"], 0.30*m["a_sp"] + 0.70*m["d_sp"]),
        ("HYBRID ADR (30A/50D/20R)", 0.30*m["a_p50"] + 0.50*m["d_p50"] + 0.20*m["r_p50"], 0.30*m["a_sp"] + 0.50*m["d_sp"] + 0.20*m["r_sp"]),
        ("HYBRID ADR_r365 (30/50/20)", 0.30*m["a_p50"] + 0.50*m["d365_p50"] + 0.20*m["r_p50"], 0.30*m["a_sp"] + 0.50*m["d365_sp"] + 0.20*m["r_sp"]),
        ("HYBRID ADR_r180 (30/50/20)", 0.30*m["a_p50"] + 0.50*m["d180_p50"] + 0.20*m["r_p50"], 0.30*m["a_sp"] + 0.50*m["d180_sp"] + 0.20*m["r_sp"]),
        ("HYBRID AD_r365 (40A/40D/20R)", 0.40*m["a_p50"] + 0.40*m["d365_p50"] + 0.20*m["r_p50"], 0.40*m["a_sp"] + 0.40*m["d365_sp"] + 0.20*m["r_sp"]),
    ]
    for name, p, s in candidates:
        pa, sa = p.to_numpy(dtype=float), s.to_numpy(dtype=float)
        rows.append(_eval(name, m, _active_rule(pa, sa), pa, sa))

    # Weather-stress + directional scarcity test on best hybrid (30A/50D/20R)
    hp = (0.30*m["a_p50"] + 0.50*m["d_p50"] + 0.20*m["r_p50"]).to_numpy(dtype=float)
    hs = (0.30*m["a_sp"] + 0.50*m["d_sp"] + 0.20*m["r_sp"]).to_numpy(dtype=float)
    sc = m["sp_scarc"].to_numpy(dtype=float)
    fr = m["sp_fear"].to_numpy(dtype=float)

    # Observable weather-stress flag: extreme cold (< -12C / 10F) OR extreme heat (> 32C / 90F) OR very high wind (> 14 m/s)
    temp = m["temp_msp_c"].to_numpy(dtype=float) if "temp_msp_c" in m.columns else np.zeros(len(m))
    wspd = m["wind_corridor_speed100_mean"].to_numpy(dtype=float) if "wind_corridor_speed100_mean" in m.columns else np.zeros(len(m))
    wx_stress = (temp < -12.0) | (temp > 32.0) | (wspd > 14.0)
    logger.info("Weather-stress hours: %d / %d (%.1f%%)", wx_stress.sum(), len(m), wx_stress.mean()*100)

    # Rule W1: Base hybrid + directional scarcity DEC override (when scarcity > 0.15 & fear < scarcity)
    mw_base = _active_rule(hp, hs)
    mw_w1 = np.where((sc >= 0.15) & (sc > fr * 1.2), -1.0, mw_base)
    rows.append(_eval("HYBRID + DirScarcDEC (sc>=15%)", m, mw_w1, hp, hs))

    # Rule W2: Base hybrid + weather-aware (on wx_stress: raise INC hurdle to $4, lower DEC hurdle to -$2, allow DEC if sc>=10%)
    mw_w2 = np.where(
        wx_stress,
        np.where((sc >= 0.10) & (sc > fr), -1.0,
                 np.where((hp > 4.0) & (hs < 0.15), 1.0,
                          np.where((hp < -2.0) & (hs < 0.15), -1.0, 0.0))),
        mw_base,
    )
    rows.append(_eval("HYBRID + WxStress(INC>4/DEC<-2)", m, mw_w2, hp, hs))

    # Rule W3: Directional filter (only block INC on scarcity risk, NOT fear risk!)
    mw_w3 = np.where((hp > 2.0) & (sc < 0.12), 1.0,
                     np.where((hp < -5.0) & (fr < 0.12), -1.0, 0.0))
    rows.append(_eval("HYBRID + DirFilter (sc<12/fr<12)", m, mw_w3, hp, hs))

    print("\n=== 540-DAY OOS HYBRID ENSEMBLE ABLATION ($0.50/MWh fee, 1 MW) ===")
    print(f"{'Model / Rule':33s} | {'Net P&L':>8s} | {'ex-S17':>7s} | {'Shrp':>4s} | {'MaxDD':>7s} | {'Calm':>4s} | {'Win%':>5s} | {'Hrs':>5s} | {'DEC':>3s} | {'MAE':>5s} | {'AUC':>5s}")
    print("-" * 116)
    for r in rows:
        print(f"{r['name']:33s} | {r['net_pnl']:+8,.0f} | {r['net_ex_sep17']:+7,.0f} | {r['sharpe']:4.2f} | {r['max_dd']:+7,.0f} | {r['calmar']:4.2f} | {r['win_rate']:4.1f}% | {r['active_hrs']:5d} | {r['dec_hrs']:3d} | {r['mae']:5.2f} | {r['auc']:5.3f}")

    (REPORTS_DIR / "hybrid_ablation.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
