"""Isolated Research Lab experiment: Two-Sided Directional Spike Classifiers.

Compares the live symmetric spike veto (`|DA-RT| > $100`) against separate
50/50 Ensemble (A+D) directional classifiers:
  - P_scarcity = P(RT - DA > $100)  -> hurts INC, helps DEC
  - P_fear     = P(DA - RT > $100)  -> hurts DEC, helps INC

Evaluated strictly apples-to-apples against the live $144,488
Ensemble (AD · Vol-Sized) champion under Dynamic Vol-Fee ($0.50-$5.00/MWh).
Writes ONLY to `reports/experiments/two_sided_spike.json` (zero production impact).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from features import get_feature_columns
from shadow_challenger import (
    FEATURES_PATH,
    HGB_CLF_PARAMS,
    REPORTS_DIR,
    TAIL_THRESHOLD,
    _attach_solar_outages,
)

logger = logging.getLogger(__name__)
EXP_DIR = REPORTS_DIR / "experiments"


def _dynamic_fee_and_vol(oof: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dd = oof.groupby("operating_date")["da_rt_spread"].std().reset_index().sort_values("operating_date")
    dd["l2std"] = dd["da_rt_spread"].shift(2).fillna(dd["da_rt_spread"].median())
    merged = oof[["operating_date"]].merge(dd[["operating_date", "l2std"]], on="operating_date", how="left")
    l2std = merged["l2std"].to_numpy(dtype=float)
    fee = np.clip(0.50 + 0.04 * np.maximum(0.0, l2std - 15.0), 0.50, 5.00)
    vol_mult = np.clip(l2std / 20.0, 0.5, 1.5)
    return l2std, fee, vol_mult


def _fit_fold_directional(
    df: pd.DataFrame, te_dates: set, tr_end, a_cols: list[str], d_cols: list[str]
) -> pd.DataFrame:
    tr = df[df["operating_date"] < tr_end]
    te = df[df["operating_date"].isin(te_dates)].copy()
    y_tr = tr["da_rt_spread"].to_numpy(dtype=float)
    y_scarc = (y_tr < -TAIL_THRESHOLD).astype(int)  # RT >> DA
    y_fear = (y_tr > TAIL_THRESHOLD).astype(int)    # DA >> RT

    clf_a_sc = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[a_cols], y_scarc)
    clf_a_fr = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[a_cols], y_fear)
    clf_d_sc = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], y_scarc)
    clf_d_fr = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], y_fear)

    out = te[["operating_date", "est_he"]].copy()
    out["sp_scarc_ens"] = 0.5 * (
        clf_a_sc.predict_proba(te[a_cols])[:, 1] + clf_d_sc.predict_proba(te[d_cols])[:, 1]
    )
    out["sp_fear_ens"] = 0.5 * (
        clf_a_fr.predict_proba(te[a_cols])[:, 1] + clf_d_fr.predict_proba(te[d_cols])[:, 1]
    )
    return out


def _score(name: str, oof: pd.DataFrame, base_mw: np.ndarray, vol_mult: np.ndarray, fee: np.ndarray) -> dict:
    mw = base_mw * vol_mult
    dart = oof["da_rt_spread"].to_numpy(dtype=float)
    pnl = mw * dart - np.abs(mw) * fee
    daily = pd.Series(pnl).groupby(oof["operating_date"].astype(str).values, sort=True).sum()
    net = float(daily.sum())
    sd = float(daily.std(ddof=0))
    sharpe = float((daily.mean() / sd) * np.sqrt(365.0)) if sd > 0 else 0.0
    eq = daily.cumsum()
    mdd = float((eq - eq.cummax()).min())
    active = mw != 0
    win = float((pnl[active] > 0).mean() * 100.0) if active.any() else 0.0
    d_str = pd.Series(daily.index.astype(str))
    ex_jan26 = float(daily[~d_str.str.startswith("2026-01").values].sum())
    ex_sep17 = float(daily[d_str.values != "2026-09-17"].sum())
    return {
        "name": name,
        "net_pnl": round(net, 0),
        "sharpe": round(sharpe, 2),
        "max_dd": round(mdd, 0),
        "win_rate": round(win, 1),
        "active_hrs": int(active.sum()),
        "dec_hrs": int((mw < 0).sum()),
        "ex_jan26": round(ex_jan26, 0),
        "ex_sep17": round(ex_sep17, 0),
    }


def main() -> None:
    oof_ens = pd.read_parquet(REPORTS_DIR / "spread_oof_ens.parquet")
    oof_ens["operating_date"] = oof_ens["operating_date"].astype(str)

    df = pd.read_parquet(FEATURES_PATH)
    df = df[df["da_rt_spread"].notna()].copy()
    df["operating_date"] = df["operating_date"].astype(str)
    a_cols = [c for c in get_feature_columns(df) if c in df.columns]
    df, extra_cols = _attach_solar_outages(df)
    d_cols = a_cols + extra_cols

    # Use exact fold boundaries present in spread_oof_ens.parquet
    fold_col = "fold" if "fold" in oof_ens.columns else None
    if fold_col is None:
        ref = pd.read_parquet(REPORTS_DIR / "spread_oof.parquet")[["operating_date", "est_he", "fold"]].copy()
        ref["operating_date"] = ref["operating_date"].astype(str)
        oof_ens = oof_ens.merge(ref, on=["operating_date", "est_he"], how="left")

    folds = []
    for fid, g in oof_ens.groupby("fold", sort=True):
        te_dates = set(g["operating_date"].unique())
        tr_end = min(te_dates)
        folds.append((fid, te_dates, tr_end))

    logger.info("Fitting %d walk-forward folds (A+D directional classifiers)...", len(folds))
    parts = Parallel(n_jobs=4)(
        delayed(_fit_fold_directional)(df, te_d, tr_e, a_cols, d_cols) for _, te_d, tr_e in folds
    )
    dir_oof = pd.concat(parts, ignore_index=True)
    m = oof_ens.merge(dir_oof, on=["operating_date", "est_he"], how="left")
    m = m.sort_values(["operating_date", "est_he"]).reset_index(drop=True)

    dart = m["da_rt_spread"].to_numpy(dtype=float)
    auc_sym = float(roc_auc_score((np.abs(dart) > TAIL_THRESHOLD).astype(int), m["spike_prob"]))
    auc_sc = float(roc_auc_score((dart < -TAIL_THRESHOLD).astype(int), m["sp_scarc_ens"]))
    auc_fr = float(roc_auc_score((dart > TAIL_THRESHOLD).astype(int), m["sp_fear_ens"]))
    logger.info("OOS AUC | Symmetric: %.3f | Scarcity (RT>>DA): %.3f | Fear (DA>>RT): %.3f", auc_sym, auc_sc, auc_fr)

    _, fee, vol_mult = _dynamic_fee_and_vol(m)
    p50 = m["spread_p50"].to_numpy(dtype=float)
    sp = m["spike_prob"].to_numpy(dtype=float)
    sc = m["sp_scarc_ens"].to_numpy(dtype=float)
    fr = m["sp_fear_ens"].to_numpy(dtype=float)

    variants = [
        ("Champion: Symmetric Veto (sp<15%)", np.where((p50 > 2.0) & (sp < 0.15), 1.0, np.where((p50 < -5.0) & (sp < 0.15), -1.0, 0.0))),
        ("Asym Veto (sc<10%, fr<10%)", np.where((p50 > 2.0) & (sc < 0.10), 1.0, np.where((p50 < -5.0) & (fr < 0.10), -1.0, 0.0))),
        ("Asym Veto (sc<15%, fr<15%)", np.where((p50 > 2.0) & (sc < 0.15), 1.0, np.where((p50 < -5.0) & (fr < 0.15), -1.0, 0.0))),
        ("Asym Veto (sc<20%, fr<20%)", np.where((p50 > 2.0) & (sc < 0.20), 1.0, np.where((p50 < -5.0) & (fr < 0.20), -1.0, 0.0))),
        ("Asym + Flip DEC (sc>=20% & p50<0)", np.where((p50 > 2.0) & (sc < 0.15), 1.0, np.where(((p50 < -5.0) & (fr < 0.15)) | ((sc >= 0.20) & (p50 < 0)), -1.0, 0.0))),
    ]

    results = [_score(lbl, m, mw, vol_mult, fee) for lbl, mw in variants]
    champ = results[0]
    for r in results:
        logger.info(
            "%-36s | Net: $%+8.0f | Sh: %.2f | DD: $%+7.0f | exJan26: $%+7.0f | exSep17: $%+7.0f | WR: %.1f%% | DEC: %d",
            r["name"], r["net_pnl"], r["sharpe"], r["max_dd"], r["ex_jan26"], r["ex_sep17"], r["win_rate"], r["dec_hrs"],
        )

    best = max(results[1:], key=lambda x: x["net_pnl"])
    promoted = (best["net_pnl"] > champ["net_pnl"]) and (best["sharpe"] >= champ["sharpe"]) and (best["ex_jan26"] >= champ["ex_jan26"])

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "name": f"Two-Sided Spike Classifiers — Best: {best['name']}",
        "status": "candidate" if promoted else "rejected",
        "net_pnl": best["net_pnl"],
        "sharpe": best["sharpe"],
        "max_dd": best["max_dd"],
        "notes": (
            f"OOS AUC sym={auc_sym:.3f}, scarcity(RT>>DA)={auc_sc:.3f}, fear(DA>>RT)={auc_fr:.3f}. "
            f"vs Champion ${champ['net_pnl']:+,.0f} (Sharpe {champ['sharpe']:.2f}, DD ${champ['max_dd']:+,.0f}, "
            f"exJan26 ${champ['ex_jan26']:+,.0f}). Best exJan26 ${best['ex_jan26']:+,.0f}, exSep17 ${best['ex_sep17']:+,.0f}."
        ),
        "aucs": {"sym": round(auc_sym, 3), "scarcity": round(auc_sc, 3), "fear": round(auc_fr, 3)},
        "variants": results,
    }
    out_path = EXP_DIR / "two_sided_spike.json"
    out_path.write_text(json.dumps(summary, indent=2))
    logger.info("Saved -> %s (status=%s)", out_path, summary["status"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
