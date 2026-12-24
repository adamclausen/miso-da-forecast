"""Isolated Research Lab experiment: MISO DA Binding Constraints (Shadow Prices).

Tests whether strictly leak-free D-1 DA binding constraints (known at D-2 ~13:30 CT,
well before D-1 09:30 CT bid cutoff) improve our $144,488 Ensemble (AD · Vol-Sized)
champion across 540 OOS days under Dynamic Vol-Fee ($0.50-$5.00/MWh).

Writes ONLY to `reports/experiments/binding_constraints.json` (zero production impact).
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
BC_PATH = Path("data/raw/miso/da_bc_raw_hist.parquet")
MN_REGEX = r"NSP|GRE|OTP|MP |\/MP\/|\/MP\)|XEL|MINN|SMMPA|MRES|ITCM|ALTE|DPC|MDU|WAPA"


def _parse_money(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.strip()
    neg = cleaned.str.startswith("(") & cleaned.str.endswith(")")
    num = cleaned.str.replace(r"[$,()]", "", regex=True)
    vals = pd.to_numeric(num, errors="coerce").fillna(0.0)
    return np.where(neg, -vals, vals)


def _build_bc_features() -> pd.DataFrame:
    bc = pd.read_parquet(BC_PATH)
    bc["sp"] = _parse_money(bc["Shadow Price"])
    bc["abs_sp"] = np.abs(bc["sp"])
    bc["operating_date"] = pd.to_datetime(bc["Market Date"], errors="coerce")
    bc["est_he"] = pd.to_numeric(bc["Hour of Occurrence"], errors="coerce")
    bc = bc.dropna(subset=["operating_date", "est_he"]).copy()
    bc["est_he"] = bc["est_he"].astype(int)

    branch_col = [c for c in bc.columns if "Branch" in c][0]
    bc["is_mn"] = bc[branch_col].astype(str).str.upper().str.contains(MN_REGEX, regex=True, na=False)
    bc["mn_abs_sp"] = np.where(bc["is_mn"], bc["abs_sp"], 0.0)

    hr = (
        bc.groupby(["operating_date", "est_he"], as_index=False)
        .agg(
            bc_cnt=("abs_sp", "size"),
            bc_abs_sp_sum=("abs_sp", "sum"),
            bc_max_sp=("abs_sp", "max"),
            bc_mn_abs_sp=("mn_abs_sp", "sum"),
        )
    )
    # Anti-leakage: shift Market Date forward by +1 day so day D only sees D-1 DA binding constraints
    # (D-1 DA market clears at D-2 ~13:30 CT, strictly before D-1 09:30 CT bid cutoff).
    hr["operating_date"] = (hr["operating_date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    return hr.rename(
        columns={
            "bc_cnt": "bc_cnt_lag24",
            "bc_abs_sp_sum": "bc_abs_sp_sum_lag24",
            "bc_max_sp": "bc_max_sp_lag24",
            "bc_mn_abs_sp": "bc_mn_abs_sp_lag24",
        }
    )


def _fit_fold_bc(df: pd.DataFrame, te_dates: set, tr_end, a_cols: list[str], d_cols: list[str]) -> pd.DataFrame:
    tr = df[df["operating_date"] < tr_end]
    te = df[df["operating_date"].isin(te_dates)].copy()
    y_tr = tr["da_rt_spread"].to_numpy(dtype=float)
    tail_tr = (np.abs(y_tr) > TAIL_THRESHOLD).astype(int)

    reg_a = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[a_cols], y_tr)
    clf_a = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[a_cols], tail_tr)
    reg_d = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[d_cols], y_tr)
    clf_d = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[d_cols], tail_tr)

    out = te[["operating_date", "est_he"]].copy()
    out["p50_bc"] = 0.5 * (reg_a.predict(te[a_cols]) + reg_d.predict(te[d_cols]))
    out["sp_bc"] = 0.5 * (clf_a.predict_proba(te[a_cols])[:, 1] + clf_d.predict_proba(te[d_cols])[:, 1])
    return out


def main() -> None:
    bc_hr = _build_bc_features()
    bc_cols = ["bc_cnt_lag24", "bc_abs_sp_sum_lag24", "bc_max_sp_lag24", "bc_mn_abs_sp_lag24"]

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
    df, extra_cols = _attach_solar_outages(df)
    d_base = a_base + extra_cols

    df = df.merge(bc_hr, on=["operating_date", "est_he"], how="left")
    for c in bc_cols:
        df[c] = df[c].fillna(0.0)

    a_bc = a_base + bc_cols
    d_bc = d_base + bc_cols

    m = oof_ens.merge(
        df[["operating_date", "est_he"] + bc_cols].drop_duplicates(["operating_date", "est_he"]),
        on=["operating_date", "est_he"],
        how="left",
    ).sort_values(["operating_date", "est_he"]).reset_index(drop=True)

    is_spk = np.abs(m["da_rt_spread"].to_numpy(dtype=float)) > TAIL_THRESHOLD
    miso_spk = float(m.loc[is_spk, "bc_abs_sp_sum_lag24"].mean())
    miso_nrm = float(m.loc[~is_spk, "bc_abs_sp_sum_lag24"].mean())
    mn_spk = float(m.loc[is_spk, "bc_mn_abs_sp_lag24"].mean())
    mn_nrm = float(m.loc[~is_spk, "bc_mn_abs_sp_lag24"].mean())
    print(f"DIAG | Spike hrs={is_spk.sum()} | MISO sum|SP|: spike={miso_spk:.0f} vs nrm={miso_nrm:.0f} | MN sum|SP|: spike={mn_spk:.0f} vs nrm={mn_nrm:.0f}")

    folds = [(fid, set(g["operating_date"].unique()), min(g["operating_date"].unique())) for fid, g in m.groupby("fold", sort=True)]
    parts = Parallel(n_jobs=4)(delayed(_fit_fold_bc)(df, te_d, tr_e, a_bc, d_bc) for _, te_d, tr_e in folds)
    m = m.merge(pd.concat(parts, ignore_index=True), on=["operating_date", "est_he"], how="left")

    auc_base = float(roc_auc_score(is_spk.astype(int), m["spike_prob"]))
    auc_bc = float(roc_auc_score(is_spk.astype(int), m["sp_bc"]))
    print(f"OOS Spike AUC | Base: {auc_base:.3f} | +BindingConstraints: {auc_bc:.3f}")

    _, fee, vol_mult = _dynamic_fee_and_vol(m)
    p50 = m["spread_p50"].to_numpy(dtype=float)
    sp = m["spike_prob"].to_numpy(dtype=float)
    base_mw = np.where((p50 > 2.0) & (sp < 0.15), 1.0, np.where((p50 < -5.0) & (sp < 0.15), -1.0, 0.0))

    p50_b = m["p50_bc"].to_numpy(dtype=float)
    sp_b = m["sp_bc"].to_numpy(dtype=float)
    ml_bc_mw = np.where((p50_b > 2.0) & (sp_b < 0.15), 1.0, np.where((p50_b < -5.0) & (sp_b < 0.15), -1.0, 0.0))

    m95 = float(m["bc_abs_sp_sum_lag24"].quantile(0.95))
    mn95 = float(m["bc_mn_abs_sp_lag24"].quantile(0.95))
    m_arr = m["bc_abs_sp_sum_lag24"].to_numpy(dtype=float)
    mn_arr = m["bc_mn_abs_sp_lag24"].to_numpy(dtype=float)

    variants = [
        ("Champion: Ensemble (AD · Vol-Sized)", base_mw),
        ("Overlay: Halve if MISO |SP|>p95", np.where(m_arr > m95, 0.5 * base_mw, base_mw)),
        ("Overlay: Skip if MISO |SP|>p95", np.where(m_arr > m95, 0.0, base_mw)),
        ("Overlay: Halve if MN |SP|>p95", np.where(mn_arr > mn95, 0.5 * base_mw, base_mw)),
        ("ML Retrain: AD + 4 BC shadow cols", ml_bc_mw),
    ]

    results = [_score(lbl, m, mw, vol_mult, fee) for lbl, mw in variants]
    champ = results[0]
    for r in results:
        print(
            f"{r['name']:<38} | Net: ${r['net_pnl']:+8,.0f} | Sh: {r['sharpe']:.2f} | "
            f"DD: ${r['max_dd']:+7,.0f} | exJan26: ${r['ex_jan26']:+7,.0f} | exSep17: ${r['ex_sep17']:+7,.0f} | WR: {r['win_rate']:.1f}%"
        )

    best = max(results[1:], key=lambda x: (x["sharpe"], x["net_pnl"]))
    d_pnl_pct = ((best["net_pnl"] - champ["net_pnl"]) / champ["net_pnl"]) * 100.0
    d_sh = best["sharpe"] - champ["sharpe"]
    passes_both = (best["net_pnl"] > champ["net_pnl"]) and (best["sharpe"] >= champ["sharpe"])
    passes_eff = (d_pnl_pct < 0) and (d_sh > 0) and (best["sharpe"] >= 2.00) and ((d_sh / abs(d_pnl_pct)) >= 0.10)

    summary = {
        "name": f"MISO Binding Constraints — Best: {best['name']}",
        "status": "candidate" if (passes_both or passes_eff) else "rejected",
        "net_pnl": best["net_pnl"],
        "sharpe": best["sharpe"],
        "max_dd": best["max_dd"],
        "notes": (
            f"D-1 leak-free shadow prices (403K rows, 2024-2026). "
            f"MISO sum|SP| spike={miso_spk:.0f} vs normal={miso_nrm:.0f}; MN sum|SP| spike={mn_spk:.0f} vs normal={mn_nrm:.0f}. "
            f"AUC base={auc_base:.3f} vs +BC={auc_bc:.3f}. exJan26 ${best['ex_jan26']:+,.0f}."
        ),
        "variants": results,
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "binding_constraints.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved -> reports/experiments/binding_constraints.json (status={summary['status']})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
