"""Export 540-day OOS 4-hub diversified portfolio curves (dynamic vol-fee).

Uses data/raw/miso/research_hubs/{da,rt}_hourly_lmp.parquet (MINN, IL, IN, LA)
with strictly leak-free hub-specific lags + shared grid/weather features.

Outputs:
  - reports/portfolio_4hub_daily.parquet
  - reports/portfolio_4hub_summary.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from features import EST_TZ
from shadow_challenger import HGB_CLF_PARAMS, HGB_REG_PARAMS, REPORTS_DIR, TAIL_THRESHOLD

HUBS = ("MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB", "LOUISIANA.HUB")
RESEARCH_DIR = Path("data/raw/miso/research_hubs")
logger = logging.getLogger(__name__)


def _dynamic_fee(l2std: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(0.50 + 0.04 * np.maximum(0.0, np.asarray(l2std, dtype=float) - 15.0), 0.50, 5.00)


def main() -> None:
    da = pd.read_parquet(RESEARCH_DIR / "da_hourly_lmp.parquet")
    rt = pd.read_parquet(RESEARCH_DIR / "rt_hourly_lmp.parquet")
    da["ts"] = pd.to_datetime(da["Interval Start"], utc=True)
    rt["ts"] = pd.to_datetime(rt["Interval Start"], utc=True)
    hubs_df = da[["ts", "Location", "LMP", "Energy", "Congestion", "Loss"]].rename(
        columns={"LMP": "da_lmp", "Energy": "da_mec", "Congestion": "da_mcc", "Loss": "da_mlc"}
    ).merge(rt[["ts", "Location", "LMP"]].rename(columns={"LMP": "rt_lmp"}), on=["ts", "Location"], how="inner")
    hubs_df["dart"] = hubs_df["da_lmp"] - hubs_df["rt_lmp"]
    hubs_df["op_date"] = hubs_df["ts"].dt.tz_convert(EST_TZ).dt.date

    base = pd.read_parquet("data/processed/features_hourly.parquet")
    base["ts"] = pd.to_datetime(base["interval_start"], utc=True)
    shared_cols = [
        c for c in base.columns
        if any(k in c for k in ("lf_", "wind_", "msp_", "fargo_", "sioux_falls_", "worthington_", "mason_city_", "hour_", "dow_", "is_weekend", "month_"))
        and base[c].dtype.kind in "fiu"
    ]
    shared = base[["ts"] + shared_cols].drop_duplicates("ts", keep="last")

    daily_dyn: dict[str, pd.Series] = {}
    daily_flat: dict[str, pd.Series] = {}
    hub_stats: dict[str, dict] = {}

    for hub in HUBS:
        df = hubs_df[hubs_df["Location"] == hub].sort_values("ts").reset_index(drop=True)
        for lag in (24, 48, 72, 168):
            df[f"h_da_lag{lag}"] = df["da_lmp"].shift(lag)
            df[f"h_mcc_lag{lag}"] = df["da_mcc"].shift(lag)
        for lag in (48, 72, 168):
            df[f"h_rt_lag{lag}"] = df["rt_lmp"].shift(lag)
            df[f"h_dart_lag{lag}"] = df["dart"].shift(lag)
        df["h_dart_r24_l48"] = df["dart"].shift(48).rolling(24).mean()
        df["h_dart_r168_l48"] = df["dart"].shift(48).rolling(168).mean()
        df["h_dart_std24_l48"] = df["dart"].shift(48).rolling(24).std()
        df = df.merge(shared, on="ts", how="inner").dropna(subset=["dart", "h_da_lag168", "h_rt_lag48"]).reset_index(drop=True)
        fcols = [c for c in df.columns if c.startswith("h_") or c in shared_cols]

        dates = sorted(df["op_date"].unique())
        eval_dates = dates[180:]
        fold_bounds = [eval_dates[i:i + 30] for i in range(0, len(eval_dates), 30)]

        def _fit_fold(td):
            tr = df[df["op_date"] < td[0]]
            te = df[df["op_date"].isin(td)].copy()
            y = tr["dart"].to_numpy(dtype=float)
            tail = (np.abs(y) > TAIL_THRESHOLD).astype(int)
            reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[fcols], y)
            clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[fcols], tail)
            te["p50"] = reg.predict(te[fcols])
            te["sp"] = clf.predict_proba(te[fcols])[:, 1]
            return te[["ts", "op_date", "dart", "p50", "sp"]]

        oof = pd.concat(Parallel(n_jobs=-1)(delayed(_fit_fold)(td) for td in fold_bounds), ignore_index=True)
        dd = oof.groupby("op_date")["dart"].std().reset_index().sort_values("op_date")
        dd["l2std"] = dd["dart"].shift(2).fillna(dd["dart"].median())
        oof = oof.merge(dd[["op_date", "l2std"]], on="op_date", how="left")
        oof["dir"] = np.where((oof["p50"] > 2.0) & (oof["sp"] < 0.15), 1.0,
                              np.where((oof["p50"] < -5.0) & (oof["sp"] < 0.15), -1.0, 0.0))
        oof["mw"] = oof["dir"] * np.clip(oof["l2std"] / 20.0, 0.5, 1.5)
        oof["pnl_flat"] = oof["mw"] * oof["dart"] - np.abs(oof["mw"]) * 0.50
        oof["pnl_dyn"] = oof["mw"] * oof["dart"] - np.abs(oof["mw"]) * _dynamic_fee(oof["l2std"])

        d_dyn = oof.groupby("op_date")["pnl_dyn"].sum()
        d_flat = oof.groupby("op_date")["pnl_flat"].sum()
        daily_dyn[hub] = d_dyn
        daily_flat[hub] = d_flat

        sh_d = float(d_dyn.mean() / d_dyn.std() * np.sqrt(365)) if d_dyn.std() > 0 else 0.0
        dd_d = float((d_dyn.cumsum() - d_dyn.cumsum().cummax()).min())
        hub_stats[hub] = {
            "net_dyn": round(float(d_dyn.sum()), 2),
            "sharpe_dyn": round(sh_d, 2),
            "max_dd_dyn": round(dd_d, 2),
            "net_flat": round(float(d_flat.sum()), 2),
        }
        logger.info("%s | Net(Dyn)=$%+.0f | Sharpe=%.2f | MaxDD=$%+.0f", hub, d_dyn.sum(), sh_d, dd_d)

    df_dyn = pd.DataFrame(daily_dyn).fillna(0.0).sort_index()
    df_dyn["PORTFOLIO_4HUB"] = df_dyn[list(HUBS)].mean(axis=1)
    df_dyn.index = pd.to_datetime(df_dyn.index)
    df_dyn.index.name = "operating_date"
    df_dyn.reset_index().to_parquet(REPORTS_DIR / "portfolio_4hub_daily.parquet", index=False)

    pf = df_dyn["PORTFOLIO_4HUB"]
    pf_sh = float(pf.mean() / pf.std() * np.sqrt(365)) if pf.std() > 0 else 0.0
    pf_dd = float((pf.cumsum() - pf.cumsum().cummax()).min())
    summary = {
        "hubs": hub_stats,
        "portfolio_4hub_dyn": {
            "net_dyn": round(float(pf.sum()), 2),
            "sharpe_dyn": round(pf_sh, 2),
            "max_dd_dyn": round(pf_dd, 2),
        },
        "days": int(len(df_dyn)),
    }
    (REPORTS_DIR / "portfolio_4hub_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("PORTFOLIO_4HUB (1 MW tot, DynFee): Net=$%+.0f | Sharpe=%.2f | MaxDD=$%+.0f", pf.sum(), pf_sh, pf_dd)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
