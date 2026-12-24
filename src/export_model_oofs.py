"""Export 540-day walk-forward OOS spread predictions for Model D and Ensemble (ABCD).

Matches the exact expanding-window folds in `reports/spread_oof.parquet` (Model A)
and the exact feature specs in `src/shadow_challenger.py`:
  - A: base 86 features (read from `reports/spread_oof.parquet`)
  - B: base + wind/netload features
  - C: base + gas/heatrate features
  - D: base + MISO solar + outage forecast features
  - ENS_ABCD: equal-weight average of (A, B, C, D) p50 and spike_prob

Outputs:
  - reports/spread_oof_d.parquet
  - reports/spread_oof_ens.parquet
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from experiment_ensemble import _attach_domain_features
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


def _fit_one_fold(
    df: pd.DataFrame,
    fold_id: int,
    test_dates: set,
    train_end_date,
    feat_sets: dict[str, list[str]],
) -> pd.DataFrame:
    tr = df[df["operating_date"] < train_end_date]
    te = df[df["operating_date"].isin(test_dates)].copy()
    y_tr = tr["da_rt_spread"]
    tail_tr = (y_tr.abs() > TAIL_THRESHOLD).astype(int)

    out = te[["interval_start", "operating_date", "est_he", "da_lmp", "rt_lmp", "da_rt_spread", "fold"]].copy()
    for key, cols in feat_sets.items():
        reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS)
        reg.fit(tr[cols], y_tr)
        out[f"{key}_p50"] = reg.predict(te[cols])

        clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
        clf.fit(tr[cols], tail_tr)
        out[f"{key}_sp"] = clf.predict_proba(te[cols])[:, 1]
    return out


def main() -> None:
    oof_a = pd.read_parquet(REPORTS_DIR / "spread_oof.parquet")
    oof_a["interval_start"] = pd.to_datetime(oof_a["interval_start"], utc=True)

    df = pd.read_parquet(FEATURES_PATH).sort_values("interval_start").reset_index(drop=True)
    df["interval_start"] = pd.to_datetime(df["interval_start"], utc=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)
    base_cols = get_feature_columns(df)
    df, wind_cols, gas_cols, _ = _attach_domain_features(df)
    df, so_cols = _attach_solar_outages(df)

    # Align exact fold mapping from Model A's OOF
    fold_map = oof_a[["interval_start", "fold"]].drop_duplicates("interval_start")
    df = df.merge(fold_map, on="interval_start", how="left")

    feat_sets = {
        "b": base_cols + wind_cols,
        "c": base_cols + gas_cols,
        "d": base_cols + so_cols,
    }
    folds = sorted(int(f) for f in oof_a["fold"].unique())
    tasks = []
    for f in folds:
        te_dates = set(oof_a.loc[oof_a["fold"] == f, "operating_date"].unique())
        train_end = min(te_dates)
        tasks.append((f, te_dates, train_end))

    logger.info("Running %d walk-forward folds for B, C, D...", len(tasks))
    parts = Parallel(n_jobs=-1)(
        delayed(_fit_one_fold)(df, f, td, te, feat_sets) for f, td, te in tasks
    )
    res = pd.concat(parts, ignore_index=True)

    # Merge Model A predictions
    merged = oof_a[
        ["interval_start", "operating_date", "est_he", "da_lmp", "rt_lmp", "da_rt_spread", "fold", "spread_p50", "spike_prob"]
    ].rename(columns={"spread_p50": "a_p50", "spike_prob": "a_sp"}).merge(
        res[["interval_start", "b_p50", "b_sp", "c_p50", "c_sp", "d_p50", "d_sp"]],
        on="interval_start",
        how="inner",
    )

    oof_d = merged[
        ["interval_start", "operating_date", "est_he", "da_lmp", "rt_lmp", "da_rt_spread", "fold"]
    ].copy()
    oof_d["spread_p50"] = merged["d_p50"]
    oof_d["spike_prob"] = merged["d_sp"]
    oof_d.to_parquet(REPORTS_DIR / "spread_oof_d.parquet", index=False)

    oof_ens = merged[
        ["interval_start", "operating_date", "est_he", "da_lmp", "rt_lmp", "da_rt_spread", "fold"]
    ].copy()
    oof_ens["spread_p50"] = (merged["a_p50"] + merged["b_p50"] + merged["c_p50"] + merged["d_p50"]) / 4.0
    oof_ens["spike_prob"] = (merged["a_sp"] + merged["b_sp"] + merged["c_sp"] + merged["d_sp"]) / 4.0
    oof_ens.to_parquet(REPORTS_DIR / "spread_oof_ens.parquet", index=False)

    for label, sub in [
        ("Model A (Base)", oof_a),
        ("Model D (Solar+Outages)", oof_d),
        ("Ensemble (ABCD)", oof_ens),
    ]:
        mw = np.where((sub["spread_p50"] > 2.0) & (sub["spike_prob"] < 0.15), 1.0,
                      np.where((sub["spread_p50"] < -5.0) & (sub["spike_prob"] < 0.15), -1.0, 0.0))
        pnl = mw * sub["da_rt_spread"].to_numpy(dtype=float) - np.abs(mw) * 0.50
        daily = pd.Series(pnl).groupby(sub["operating_date"].values).sum()
        sh = daily.mean() / daily.std() * np.sqrt(365) if daily.std() > 0 else 0
        logger.info("%s: n=%d | Net=$%+.2f | Sharpe=%.2f | Active=%d hrs", label, len(sub), pnl.sum(), sh, int((mw != 0).sum()))

    inc_pnl = oof_a["da_rt_spread"].to_numpy(dtype=float) - 0.50
    logger.info("Always INC: n=%d | Net=$%+.2f", len(oof_a), inc_pnl.sum())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
