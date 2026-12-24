"""Research-only test of 3 free local MISO signals (NO live pipeline changes!):
  1. MISO North/MISO Solar Generation Forecast (<= cutoff_utc)
  2. MISO North/MISO Generation Outages Forecast: Planned, Forced, Unplanned, Derated (<= cutoff_utc)
  3. Lagged D-1 Hub Spread: MINN.HUB - ILLINOIS.HUB (LMP + Congestion MCC)

Evaluates on the exact same 18 walk-forward folds ($100K, $0.50/MWh fee,
INC > $2 & DEC < -$5, both with spike_prob < 15%).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import certifi
import gridstatus
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from features import get_feature_columns

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

FEATURES_PATH = Path("data/processed/features_hourly.parquet")
IL_LMP_PATH = Path("data/raw/miso/research_il/da_hourly_lmp.parquet")
SOLAR_OUT_PATH = Path("data/raw/miso/research_solar.parquet")
OUTAGE_OUT_PATH = Path("data/raw/miso/research_outages.parquet")
OUT_JSON = Path("reports/local_miso_ablation.json")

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
_tl = threading.local()


def _fetch_solar_outage_day(d: date) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    d_str = d.isoformat()
    m = getattr(_tl, "miso", None)
    if m is None:
        m = gridstatus.MISO()
        _tl.miso = m
    sf = og = None
    try:
        s = m.get_solar_forecast(date=d_str)
        if s is not None and not s.empty:
            s = s.copy()
            for c in ("Interval Start", "Interval End", "Publish Time"):
                if c in s.columns:
                    s[c] = pd.to_datetime(s[c], utc=True, errors="coerce")
            s["File Date"] = d_str
            sf = s
    except Exception:
        pass
    try:
        o = m.get_generation_outages_forecast(date=d_str)
        if o is not None and not o.empty:
            o = o.copy()
            for c in ("Interval Start", "Interval End", "Publish Time"):
                if c in o.columns:
                    o[c] = pd.to_datetime(o[c], utc=True, errors="coerce")
            o["File Date"] = d_str
            og = o
    except Exception:
        pass
    return sf, og


def fetch_research_mom(start: date = date(2024, 12, 23), end: date = date(2026, 12, 22), workers: int = 8) -> None:
    if SOLAR_OUT_PATH.exists() and OUTAGE_OUT_PATH.exists():
        logger.info("Using cached solar & outage research files.")
        return
    dates = []
    cur = start
    while cur <= end:
        dates.append(cur)
        cur += timedelta(days=1)
    s_frames, o_frames = [], []
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_solar_outage_day, d) for d in dates]
        for i, fut in enumerate(as_completed(futs), 1):
            sf, og = fut.result()
            if sf is not None:
                s_frames.append(sf)
            if og is not None:
                o_frames.append(og)
            if i % 150 == 0 or i == len(dates):
                logger.info("MOM solar+outage progress: %d/%d (%.1fs)", i, len(dates), time.monotonic() - t0)
    if s_frames:
        pd.concat(s_frames, ignore_index=True).to_parquet(SOLAR_OUT_PATH, index=False)
    if o_frames:
        pd.concat(o_frames, ignore_index=True).to_parquet(OUTAGE_OUT_PATH, index=False)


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


def _run_fold(f_idx: int, df: pd.DataFrame, cols: list[str], train_d: list, test_d: list) -> tuple[int, pd.DataFrame]:
    tr_m = df["operating_date"].isin(train_d)
    te_m = df["operating_date"].isin(test_d)
    X_tr, X_te = df.loc[tr_m, cols], df.loc[te_m, cols]
    y_tr = df.loc[tr_m, "da_rt_spread"]
    tail_tr = (y_tr.abs() > TAIL_THRESHOLD).astype(int)
    out = df.loc[te_m, ["interval_start", "operating_date", "da_rt_spread"]].copy()
    reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS)
    reg.fit(X_tr, y_tr)
    out["p50"] = reg.predict(X_te)
    if tail_tr.nunique() > 1:
        clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
        clf.fit(X_tr, tail_tr)
        out["sp"] = clf.predict_proba(X_te)[:, 1]
    else:
        out["sp"] = float(tail_tr.mean())
    return f_idx, out


def _eval(name: str, oof: pd.DataFrame, n_feats: int) -> dict:
    s = oof["da_rt_spread"].to_numpy(float)
    p50 = oof["p50"].to_numpy(float)
    sp = oof["sp"].to_numpy(float)
    y_tail = (np.abs(s) > TAIL_THRESHOLD).astype(int)
    mae = float(np.mean(np.abs(s - p50)))
    auc = float(roc_auc_score(y_tail, sp))
    mw = np.where((p50 > 2.0) & (sp < 0.15), 1.0, np.where((p50 < -5.0) & (sp < 0.15), -1.0, 0.0))
    net = mw * s - np.abs(mw) * FEE_PER_MWH
    d = pd.Series(net).groupby(oof["operating_date"].values).sum()
    sh = float((d.mean() / d.std(ddof=1)) * np.sqrt(365.0))
    dd = float((d.cumsum() - d.cumsum().cummax()).min())
    wr = float((net[mw != 0] > 0).mean())
    return {
        "name": name, "n_features": n_feats, "mae": round(mae, 3), "auc": round(auc, 3),
        "net_pnl": round(float(net.sum()), 2), "win_rate": round(wr, 3), "sharpe": round(sh, 2),
        "max_dd": round(dd, 2), "worst_hr": round(float(net.min()), 2),
        "dec_hrs": int((mw < 0).sum()), "inc_hrs": int((mw > 0).sum()),
    }


def run_ablation() -> None:
    df = pd.read_parquet(FEATURES_PATH).sort_values("interval_start").reset_index(drop=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)
    base_cols = get_feature_columns(df)

    solar_cols: list[str] = []
    if SOLAR_OUT_PATH.exists():
        sf = pd.read_parquet(SOLAR_OUT_PATH)
        sf["Interval Start"] = pd.to_datetime(sf["Interval Start"], utc=True)
        sf["Publish Time"] = pd.to_datetime(sf["Publish Time"], utc=True)
        m = df[["interval_start", "cutoff_utc"]].rename(columns={"interval_start": "Interval Start"}).merge(
            sf[["Interval Start", "Publish Time", "North", "MISO"]], on="Interval Start", how="left"
        )
        m = m[m["Publish Time"] <= m["cutoff_utc"]].sort_values(["Interval Start", "Publish Time"]).drop_duplicates("Interval Start", keep="last")
        m = m.rename(columns={"Interval Start": "interval_start", "North": "sf_north_mw", "MISO": "sf_miso_mw"})
        df = df.merge(m[["interval_start", "sf_north_mw", "sf_miso_mw"]], on="interval_start", how="left")
        df["sf_north_ramp_1h"] = df["sf_north_mw"].diff(1)
        solar_cols = ["sf_north_mw", "sf_miso_mw", "sf_north_ramp_1h"]
        logger.info("Solar coverage: %.1f%%", df["sf_north_mw"].notna().mean() * 100)

    outage_cols: list[str] = []
    if OUTAGE_OUT_PATH.exists():
        og = pd.read_parquet(OUTAGE_OUT_PATH)
        og["Interval Start"] = pd.to_datetime(og["Interval Start"], utc=True)
        og["Publish Time"] = pd.to_datetime(og["Publish Time"], utc=True)
        og["op_date"] = og["Interval Start"].dt.tz_convert("Etc/GMT+5").dt.date
        og_n = og[og["Region"].isin(["North", "MISO"])].copy()
        og_piv = og_n.pivot_table(
            index=["op_date", "Publish Time"],
            columns="Region",
            values=["Planned Outages MW", "Forced Outages MW", "Unplanned Outages MW", "Derated Outages MW"],
            aggfunc="first",
        )
        og_piv.columns = [f"out_{c[1].lower()}_{c[0].split()[0].lower()}" for c in og_piv.columns]
        og_piv = og_piv.reset_index()
        keys = df[["interval_start", "operating_date", "cutoff_utc"]].rename(columns={"operating_date": "op_date"})
        mk = keys.merge(og_piv, on="op_date", how="left")
        mk = mk[mk["Publish Time"] <= mk["cutoff_utc"]].sort_values(["interval_start", "Publish Time"]).drop_duplicates("interval_start", keep="last")
        outage_cols = [c for c in og_piv.columns if c.startswith("out_")]
        df = df.merge(mk[["interval_start", *outage_cols]], on="interval_start", how="left")
        logger.info("Outages coverage: %.1f%% (%d cols)", df[outage_cols[0]].notna().mean() * 100, len(outage_cols))

    il_cols: list[str] = []
    if IL_LMP_PATH.exists():
        il = pd.read_parquet(IL_LMP_PATH)
        il["Interval Start"] = pd.to_datetime(il["Interval Start"], utc=True)
        il = il[["Interval Start", "LMP", "Congestion"]].rename(columns={"Interval Start": "interval_start", "LMP": "il_da_lmp", "Congestion": "il_da_mcc"})
        il = il.drop_duplicates("interval_start", keep="last")
        # Lag strictly by 24h (D-1 cleared before D-1 09:30 CT!)
        il["interval_start"] = il["interval_start"] + pd.Timedelta(hours=24)
        il = il.rename(columns={"il_da_lmp": "il_da_lmp_lag24", "il_da_mcc": "il_da_mcc_lag24"})
        df = df.merge(il, on="interval_start", how="left")
        df["mn_minus_il_lmp_lag24"] = df["da_lmp_lag_24h"] - df["il_da_lmp_lag24"]
        df["mn_minus_il_mcc_lag24"] = df["da_congestion_lag_24h"] - df["il_da_mcc_lag24"]
        il_cols = ["il_da_lmp_lag24", "mn_minus_il_lmp_lag24", "mn_minus_il_mcc_lag24"]
        logger.info("IL hub spread coverage: %.1f%%", df["mn_minus_il_lmp_lag24"].notna().mean() * 100)

    folds = _build_folds(sorted(df["operating_date"].unique()), 180, 30)
    variants = {
        "A_baseline": base_cols,
        "E_plus_solar": base_cols + solar_cols,
        "F_plus_outages": base_cols + outage_cols,
        "G_plus_il_spread": base_cols + il_cols,
        "H_all_3_local": base_cols + solar_cols + outage_cols + il_cols,
    }

    print(f"\nLocal Free MISO Signals Test ({len(folds)} folds, INC>$2 & DEC<-$5, $0.50/MWh fee)\n")
    print(f"  {'Variant':<18} {'Fts':>4} {'MAE':>6} {'AUC':>6} {'Net P&L':>10} {'WinR':>6} {'Sharpe':>7} {'MaxDD':>9} {'WorstHr':>8}")
    results = {}
    for vn, vc in variants.items():
        res = Parallel(n_jobs=-1)(delayed(_run_fold)(i, df, vc, tr, te) for i, (tr, te) in enumerate(folds, 1))
        res.sort(key=lambda x: x[0])
        oof = pd.concat([r[1] for r in res], ignore_index=True)
        m = _eval(vn, oof, len(vc))
        results[vn] = m
        print(
            f"  {vn:<18} {m['n_features']:>4} ${m['mae']:>5.2f} {m['auc']:>6.3f} "
            f"${m['net_pnl']:>9,.0f} {m['win_rate']:>6.3f} {m['sharpe']:>7.2f} ${m['max_dd']:>8,.0f} ${m['worst_hr']:>7,.0f}"
        )
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    fetch_research_mom()
    run_ablation()
