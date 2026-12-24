"""Follow-up Research Lab test: Keep symmetric veto intact + add P_fear (0.950 AUC)
only as a targeted panic-rebound rule (INC override or DEC block).

Evaluated apples-to-apples vs. $144,488 Ensemble (AD · Vol-Sized), Dynamic Vol-Fee.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment_two_sided_spike import _dynamic_fee_and_vol, _fit_fold_directional, _score
from features import get_feature_columns
from shadow_challenger import FEATURES_PATH, REPORTS_DIR, _attach_solar_outages

logger = logging.getLogger(__name__)
EXP_DIR = REPORTS_DIR / "experiments"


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
    a_cols = [c for c in get_feature_columns(df) if c in df.columns]
    df, extra_cols = _attach_solar_outages(df)
    d_cols = a_cols + extra_cols

    folds = [(fid, set(g["operating_date"].unique()), min(g["operating_date"].unique())) for fid, g in oof_ens.groupby("fold", sort=True)]
    parts = Parallel(n_jobs=4)(delayed(_fit_fold_directional)(df, te_d, tr_e, a_cols, d_cols) for _, te_d, tr_e in folds)
    m = oof_ens.merge(pd.concat(parts, ignore_index=True), on=["operating_date", "est_he"], how="left").sort_values(["operating_date", "est_he"]).reset_index(drop=True)

    _, fee, vol_mult = _dynamic_fee_and_vol(m)
    p50 = m["spread_p50"].to_numpy(dtype=float)
    sp = m["spike_prob"].to_numpy(dtype=float)
    fr = m["sp_fear_ens"].to_numpy(dtype=float)

    base = np.where((p50 > 2.0) & (sp < 0.15), 1.0, np.where((p50 < -5.0) & (sp < 0.15), -1.0, 0.0))

    variants = [
        ("Champion: Symmetric Veto (sp<15%)", base),
        ("Keep sym + Block DEC if fear>=10%", np.where((base < 0) & (fr >= 0.10), 0.0, base)),
        ("Keep sym + Unskip INC if fear>=20%", np.where((base == 0) & (p50 > 2.0) & (fr >= 0.20), 1.0, base)),
        ("Keep sym + Unskip INC if fear>=30%", np.where((base == 0) & (p50 > 2.0) & (fr >= 0.30), 1.0, base)),
        ("Keep sym + Unskip INC if fear>=40%", np.where((base == 0) & (p50 > 2.0) & (fr >= 0.40), 1.0, base)),
        ("Keep sym + Block DEC + Unskip INC(>=30%)", np.where((base < 0) & (fr >= 0.10), 0.0, np.where((base == 0) & (p50 > 2.0) & (fr >= 0.30), 1.0, base))),
    ]

    results = [_score(lbl, m, mw, vol_mult, fee) for lbl, mw in variants]
    champ = results[0]
    for r in results:
        print(
            f"{r['name']:<42} | Net: ${r['net_pnl']:+8,.0f} | Sh: {r['sharpe']:.2f} | "
            f"DD: ${r['max_dd']:+7,.0f} | exJan26: ${r['ex_jan26']:+7,.0f} | exSep17: ${r['ex_sep17']:+7,.0f} | WR: {r['win_rate']:.1f}%"
        )

    best = max(results[1:], key=lambda x: (x["sharpe"], x["net_pnl"]))
    promoted = (best["net_pnl"] > champ["net_pnl"]) and (best["sharpe"] > champ["sharpe"]) and (best["max_dd"] >= champ["max_dd"] - 500)

    summary = {
        "name": f"Fear Hybrid (Sym Veto Kept) — Best: {best['name']}",
        "status": "candidate" if promoted else "rejected",
        "net_pnl": best["net_pnl"],
        "sharpe": best["sharpe"],
        "max_dd": best["max_dd"],
        "notes": (
            f"Tested adding P_fear (0.950 AUC) on top of the live symmetric veto. "
            f"vs Champion ${champ['net_pnl']:+,.0f} (Sharpe {champ['sharpe']:.2f}, DD ${champ['max_dd']:+,.0f}, exJan26 ${champ['ex_jan26']:+,.0f}). "
            f"Best exJan26 ${best['ex_jan26']:+,.0f}, exSep17 ${best['ex_sep17']:+,.0f}."
        ),
        "variants": results,
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "fear_hybrid.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved -> reports/experiments/fear_hybrid.json (status={summary['status']})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
