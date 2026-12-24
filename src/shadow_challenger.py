"""Shadow challenger model (`ENS_ABC_avg_risk`: A_baseline + B_wind_netload + C_gas_heatrate).

Runs alongside the live champion (`A_baseline`) every morning with ZERO impact
on Model A, so both race head-to-head on real unseen out-of-sample days:
  - Uses `avg(p50_A, p50_B, p50_C) > $2.00` AND `avg(sp_A, sp_B, sp_C) < 0.15`
  - Fees baked in: `$0.50/MWh`

Modes:
  --mode train    Fit & save challenger B/C models to `models/`
  --mode run      Score prior shadow days & log latest forecast date
  --mode all      Train + run (for initial setup)

Outputs:
  - models/challenger_{b,c}_{p50,clf}.joblib
  - reports/challenger_log.parquet
  - reports/challenger_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from experiment_ensemble import _attach_domain_features
from features import EST_TZ, _add_calendar_features, _add_lag_and_rolling_features, _align_load_forecast, _compute_cutoff_utc, _pivot_weather, get_feature_columns

FEATURES_PATH = Path("data/processed/features_hourly.parquet")
LOG_A_PATH = Path("reports/daily_forecast_log.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
CHAL_LOG_PATH = REPORTS_DIR / "challenger_log.parquet"
CHAL_SUM_PATH = REPORTS_DIR / "challenger_summary.json"

TAIL_THRESHOLD = 100.0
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


SOLAR_PATH = Path("data/raw/miso/solar_forecast.parquet")
OUTAGE_PATH = Path("data/raw/miso/outages_forecast.parquet")


def _attach_solar_outages(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    cols: list[str] = []
    if SOLAR_PATH.exists():
        sf = pd.read_parquet(SOLAR_PATH)
        sf["Interval Start"] = pd.to_datetime(sf["Interval Start"], utc=True)
        sf["Publish Time"] = pd.to_datetime(sf["Publish Time"], utc=True)
        m = out[["interval_start", "cutoff_utc"]].rename(columns={"interval_start": "Interval Start"}).merge(
            sf[["Interval Start", "Publish Time", "North", "MISO"]], on="Interval Start", how="left"
        )
        m = m[m["Publish Time"] <= m["cutoff_utc"]].sort_values(["Interval Start", "Publish Time"]).drop_duplicates("Interval Start", keep="last")
        out = out.merge(m.rename(columns={"Interval Start": "interval_start", "North": "sf_north_mw", "MISO": "sf_miso_mw"})[["interval_start", "sf_north_mw", "sf_miso_mw"]], on="interval_start", how="left")
        out["sf_north_ramp_1h"] = out["sf_north_mw"].diff(1)
        cols.extend(["sf_north_mw", "sf_miso_mw", "sf_north_ramp_1h"])

    if OUTAGE_PATH.exists():
        og = pd.read_parquet(OUTAGE_PATH)
        og["Interval Start"] = pd.to_datetime(og["Interval Start"], utc=True)
        og["Publish Time"] = pd.to_datetime(og["Publish Time"], utc=True)
        og["op_date"] = og["Interval Start"].dt.tz_convert(EST_TZ).dt.date
        og_n = og[og["Region"].isin(["North", "MISO"])].copy()
        op = og_n.pivot_table(
            index=["op_date", "Publish Time"],
            columns="Region",
            values=["Planned Outages MW", "Forced Outages MW", "Unplanned Outages MW", "Derated Outages MW"],
            aggfunc="first",
        )
        op.columns = [f"out_{c[1].lower()}_{c[0].split()[0].lower()}" for c in op.columns]
        op = op.reset_index()
        mk = out[["interval_start", "operating_date", "cutoff_utc"]].rename(columns={"operating_date": "op_date"}).merge(op, on="op_date", how="left")
        mk = mk[mk["Publish Time"] <= mk["cutoff_utc"]].sort_values(["interval_start", "Publish Time"]).drop_duplicates("interval_start", keep="last")
        o_cols = [c for c in op.columns if c.startswith("out_")]
        out = out.merge(mk[["interval_start", *o_cols]], on="interval_start", how="left")
        cols.extend(o_cols)
    return out, cols


def train_challengers() -> None:
    df = pd.read_parquet(FEATURES_PATH).sort_values("interval_start").reset_index(drop=True)
    df = df.dropna(subset=["da_rt_spread", "da_lmp_lag_168h", "rt_lmp_lag_48h", "lf_lrz1_mtlf"]).reset_index(drop=True)
    base_cols = get_feature_columns(df)
    df, wind_cols, gas_cols, _ = _attach_domain_features(df)
    df, so_cols = _attach_solar_outages(df)

    y = df["da_rt_spread"]
    tail = (y.abs() > TAIL_THRESHOLD).astype(int)

    specs = {
        "b": base_cols + wind_cols,
        "c": base_cols + gas_cols,
        "d": base_cols + so_cols,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, list[str]] = {}
    for key, cols in specs.items():
        X = df[cols]
        reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS)
        reg.fit(X, y)
        joblib.dump(reg, MODELS_DIR / f"challenger_{key}_p50.joblib")

        clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS)
        clf.fit(X, tail)
        joblib.dump(clf, MODELS_DIR / f"challenger_{key}_clf.joblib")
        meta[key] = cols
        logger.info("Saved challenger_%s models (%d features)", key, len(cols))

    (MODELS_DIR / "challenger_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _dynamic_fee_mwh(l2std: float | None) -> float:
    """Conservative MISO fee + RSG uplift proxy tied to D-2 spread volatility ($0.50–$5.00/MWh)."""
    if l2std is None or not np.isfinite(l2std):
        return FEE_PER_MWH
    return round(float(np.clip(0.50 + 0.04 * max(0.0, l2std - 15.0), 0.50, 5.00)), 2)


def _ensemble_dd_brake_mult(threshold: float = -5000.0) -> float:
    """Return 0.5x if settled live Ensemble (AD) cumulative P&L sits below peak by > |threshold|, else 1.0x."""
    if not CHAL_LOG_PATH.exists():
        return 1.0
    da_p = Path("data/raw/miso/da_hourly_lmp.parquet")
    rt_p = Path("data/raw/miso/rt_hourly_lmp.parquet")
    if not (da_p.exists() and rt_p.exists()):
        return 1.0
    cl = pd.read_parquet(CHAL_LOG_PATH)
    if cl.empty or "ens_mw" not in cl.columns:
        return 1.0
    cl["interval_start_utc"] = pd.to_datetime(cl["interval_start_utc"], utc=True)
    da = pd.read_parquet(da_p)
    da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
    rt = pd.read_parquet(rt_p)
    rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
    mg = cl.merge(da[["interval_start_utc", "LMP"]].rename(columns={"LMP": "ada"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
    mg = mg.merge(rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "art"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
    settled = mg.dropna(subset=["ada", "art"])
    if settled.empty:
        return 1.0
    fees = settled["fee_mwh"].fillna(FEE_PER_MWH).to_numpy(dtype=float) if "fee_mwh" in settled.columns else np.full(len(settled), FEE_PER_MWH)
    mw = settled["ens_mw"].to_numpy(dtype=float)
    net = mw * (settled["ada"] - settled["art"]).to_numpy(dtype=float) - np.abs(mw) * fees
    daily = pd.Series(net).groupby(settled["operating_date"].values).sum().sort_index()
    eq = daily.cumsum()
    dd = float(eq.iloc[-1] - max(0.0, float(eq.max())))
    return 0.5 if dd < threshold else 1.0


def _compute_d2_spread_std(target_date: date) -> tuple[float | None, float]:
    """Return (d_minus_2_spread_std, vol_multiplier) using strictly D-2 realized DA-RT."""
    d2 = target_date - timedelta(days=2)
    da_p = Path("data/raw/miso/da_hourly_lmp.parquet")
    rt_p = Path("data/raw/miso/rt_hourly_lmp.parquet")
    if not (da_p.exists() and rt_p.exists()):
        return None, 1.0
    da = pd.read_parquet(da_p)
    rt = pd.read_parquet(rt_p)
    da["ts"] = pd.to_datetime(da["Interval Start"], utc=True)
    rt["ts"] = pd.to_datetime(rt["Interval Start"], utc=True)
    da["op_date"] = da["ts"].dt.tz_convert(EST_TZ).dt.date
    da_d2 = da[da["op_date"] == d2][["ts", "LMP"]].rename(columns={"LMP": "da"}).drop_duplicates("ts", keep="last")
    rt_d2 = rt[["ts", "LMP"]].rename(columns={"LMP": "rt"}).drop_duplicates("ts", keep="last")
    mg = da_d2.merge(rt_d2, on="ts", how="inner")
    if len(mg) < 12:
        return None, 1.0
    l2std = float((mg["da"] - mg["rt"]).std())
    if not np.isfinite(l2std):
        return None, 1.0
    vol_mult = round(float(np.clip(l2std / 20.0, 0.5, 1.5)), 2)
    return round(l2std, 2), vol_mult


def _build_target_df(target_date: date) -> pd.DataFrame:
    est_start = pd.Timestamp(year=target_date.year, month=target_date.month, day=target_date.day, hour=0, tz=EST_TZ)
    target_hours_utc = pd.date_range(est_start, periods=24, freq="h").tz_convert("UTC")
    hist_start = target_hours_utc.min() - pd.Timedelta(days=14)

    da = pd.read_parquet("data/raw/miso/da_hourly_lmp.parquet")
    da["Interval Start"] = pd.to_datetime(da["Interval Start"], utc=True)
    da = da.rename(columns={"Interval Start": "interval_start", "Location": "location", "LMP": "da_lmp", "Energy": "da_energy", "Congestion": "da_congestion", "Loss": "da_loss"})
    da = da[da["interval_start"].between(hist_start, target_hours_utc.min() - pd.Timedelta(hours=1))]
    da = da[["interval_start", "location", "da_lmp", "da_energy", "da_congestion", "da_loss"]].copy()

    placeholder = pd.DataFrame({"interval_start": target_hours_utc, "location": "MINN.HUB", "da_lmp": np.nan, "da_energy": np.nan, "da_congestion": np.nan, "da_loss": np.nan})
    combined = pd.concat([da, placeholder], ignore_index=True).sort_values("interval_start").drop_duplicates("interval_start", keep="last").reset_index(drop=True)
    combined["operating_date"] = combined["interval_start"].dt.tz_convert(EST_TZ).dt.date
    combined["cutoff_utc"] = _compute_cutoff_utc(combined["operating_date"])

    rt = pd.read_parquet("data/raw/miso/rt_hourly_lmp.parquet")
    rt["Interval Start"] = pd.to_datetime(rt["Interval Start"], utc=True)
    rt = rt.rename(columns={"Interval Start": "interval_start", "LMP": "rt_lmp"})
    rt = rt[rt["interval_start"] < target_hours_utc.min()][["interval_start", "rt_lmp"]].drop_duplicates("interval_start", keep="last")
    combined = combined.merge(rt, on="interval_start", how="left")
    combined["da_rt_spread"] = combined["da_lmp"] - combined["rt_lmp"]

    lf = pd.read_parquet("data/raw/miso/load_forecast.parquet")
    combined = combined.merge(_align_load_forecast(combined, lf), on="interval_start", how="left")

    wx_parts = [pd.read_parquet("data/raw/weather/weather_historical.parquet")]
    live_wx = Path("data/raw/weather/weather_forecast_latest.parquet")
    if live_wx.exists():
        wx_parts.append(pd.read_parquet(live_wx))
    combined = combined.merge(_pivot_weather(pd.concat(wx_parts, ignore_index=True)), on="interval_start", how="left")

    combined = _add_calendar_features(combined)
    combined = _add_lag_and_rolling_features(combined)
    combined, _, _, _ = _attach_domain_features(combined)
    combined, _ = _attach_solar_outages(combined)
    return combined[combined["operating_date"] == target_date].sort_values("interval_start").reset_index(drop=True)


def run_shadow_prediction(target_date: date | None = None) -> dict:
    if not (MODELS_DIR / "challenger_meta.json").exists():
        train_challengers()

    meta = json.loads((MODELS_DIR / "challenger_meta.json").read_text())
    base_cols = json.loads((MODELS_DIR / "feature_cols.json").read_text())

    # Default to latest operating_date logged by Model A
    if target_date is None:
        la = pd.read_parquet(LOG_A_PATH)
        target_date = date.fromisoformat(str(sorted(la["operating_date"].unique())[-1]))

    df_t = _build_target_df(target_date)
    if len(df_t) == 24:
        p50_a = joblib.load(MODELS_DIR / "spread_p50.joblib").predict(df_t[base_cols])
        sp_a = joblib.load(MODELS_DIR / "spread_spike_clf.joblib").predict_proba(df_t[base_cols])[:, 1]
        p50_b = joblib.load(MODELS_DIR / "challenger_b_p50.joblib").predict(df_t[meta["b"]])
        sp_b = joblib.load(MODELS_DIR / "challenger_b_clf.joblib").predict_proba(df_t[meta["b"]])[:, 1]
        p50_c = joblib.load(MODELS_DIR / "challenger_c_p50.joblib").predict(df_t[meta["c"]])
        sp_c = joblib.load(MODELS_DIR / "challenger_c_clf.joblib").predict_proba(df_t[meta["c"]])[:, 1]
        if "d" in meta and (MODELS_DIR / "challenger_d_p50.joblib").exists():
            p50_d = joblib.load(MODELS_DIR / "challenger_d_p50.joblib").predict(df_t[meta["d"]])
            sp_d = joblib.load(MODELS_DIR / "challenger_d_clf.joblib").predict_proba(df_t[meta["d"]])[:, 1]
            ens_p50 = 0.5 * (p50_a + p50_d)
            ens_sp = 0.5 * (sp_a + sp_d)
        else:
            p50_d = p50_a.copy()
            sp_d = sp_a.copy()
            ens_p50 = p50_a.copy()
            ens_sp = sp_a.copy()
        l2std, vol_mult = _compute_d2_spread_std(target_date)
        fee_mwh = _dynamic_fee_mwh(l2std)
        dd_brake = _ensemble_dd_brake_mult(-5000.0)
        ens_dir = np.where((ens_p50 > 2.0) & (ens_sp < 0.15), 1.0, np.where((ens_p50 < -5.0) & (ens_sp < 0.15), -1.0, 0.0))
        ens_mw = np.round(ens_dir * vol_mult * dd_brake, 2)
        d_mw = np.where((p50_d > 2.0) & (sp_d < 0.15), 1.0, np.where((p50_d < -5.0) & (sp_d < 0.15), -1.0, 0.0))
        a_mw = np.where((p50_a > 2.0) & (sp_a < 0.15), 1.0, np.where((p50_a < -5.0) & (sp_a < 0.15), -1.0, 0.0))

        ct_dt = df_t["interval_start"].dt.tz_convert("America/Chicago")
        new_rows = pd.DataFrame({
            "operating_date": target_date.isoformat(),
            "est_he": df_t["est_he"].astype(int),
            "interval_start_utc": df_t["interval_start"],
            "interval_start_ct": ct_dt.dt.strftime("%Y-%m-%d %H:%M %Z"),
            "a_spread_p50": np.round(p50_a, 2),
            "a_spike_prob": np.round(sp_a, 4),
            "a_mw": a_mw,
            "d_spread_p50": np.round(p50_d, 2),
            "d_spike_prob": np.round(sp_d, 4),
            "d_mw": d_mw,
            "ens_spread_p50": np.round(ens_p50, 2),
            "ens_spike_prob": np.round(ens_sp, 4),
            "ens_mw": ens_mw,
            "ens_vol_mult": vol_mult,
            "ens_dd_brake": dd_brake,
            "ens_l2std": l2std if l2std is not None else np.nan,
            "fee_mwh": fee_mwh,
            "wf_north_mw": np.round(df_t["wf_north_mw"].to_numpy(dtype=float), 0),
            "lf_lrz1_mtlf": np.round(df_t["lf_lrz1_mtlf"].to_numpy(dtype=float), 0),
            "hh_gas_price": np.round(df_t["hh_gas_price"].to_numpy(dtype=float), 2),
            "wind_speed100": np.round(df_t["wind_corridor_speed100_mean"].to_numpy(dtype=float), 1),
        })
        if CHAL_LOG_PATH.exists():
            old = pd.read_parquet(CHAL_LOG_PATH)
            combined = pd.concat([old, new_rows], ignore_index=True).drop_duplicates(["operating_date", "est_he"], keep="last")
        else:
            combined = new_rows
        combined.to_parquet(CHAL_LOG_PATH, index=False)

    # Settle against realized DA/RT
    summary: dict = {
        "model_a": {"name": "Model A (Base)", "settled_days": 0, "net_pnl": 0.0, "active_hrs_latest": 0, "exp_latest": 0.0, "win_rate": None},
        "model_d": {"name": "Model D (Solar+Outages)", "settled_days": 0, "net_pnl": 0.0, "active_hrs_latest": 0, "exp_latest": 0.0, "win_rate": None},
        "challenger": {"name": "Ensemble (AD)", "settled_days": 0, "net_pnl": 0.0, "active_hrs_latest": 0, "exp_latest": 0.0, "win_rate": None},
        "latest_date": target_date.isoformat(),
        "leader": "Pending live settlement",
    }
    if CHAL_LOG_PATH.exists():
        clog = pd.read_parquet(CHAL_LOG_PATH)
        clog["interval_start_utc"] = pd.to_datetime(clog["interval_start_utc"], utc=True)
        da = pd.read_parquet("data/raw/miso/da_hourly_lmp.parquet")
        da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
        rt = pd.read_parquet("data/raw/miso/rt_hourly_lmp.parquet")
        rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
        m = clog.merge(da[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
        m = m.merge(rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")

        latest = m[m["operating_date"] == target_date.isoformat()]
        if not latest.empty:
            l_fees = latest["fee_mwh"].fillna(FEE_PER_MWH).to_numpy(dtype=float) if "fee_mwh" in latest.columns else np.full(len(latest), FEE_PER_MWH)
            for k, mw_c, sp_c in [
                ("model_a", "a_mw", "a_spread_p50"),
                ("model_d", "d_mw", "d_spread_p50"),
                ("challenger", "ens_mw", "ens_spread_p50"),
            ]:
                if mw_c in latest.columns:
                    mw_l = latest[mw_c].to_numpy(dtype=float)
                    summary[k]["active_hrs_latest"] = int((mw_l != 0).sum())
                    summary[k]["exp_latest"] = round(float(np.sum(mw_l * latest[sp_c].to_numpy(dtype=float) - np.abs(mw_l) * l_fees)), 2)

        settled = m.dropna(subset=["actual_da", "actual_rt"])
        if not settled.empty:
            sp = (settled["actual_da"] - settled["actual_rt"]).to_numpy(dtype=float)
            s_fees = settled["fee_mwh"].fillna(FEE_PER_MWH).to_numpy(dtype=float) if "fee_mwh" in settled.columns else np.full(len(settled), FEE_PER_MWH)
            n_days = int(settled["operating_date"].nunique())
            best_pnl = -1e18
            best_name = "Tied"
            for k, mw_c in [("model_a", "a_mw"), ("model_d", "d_mw"), ("challenger", "ens_mw")]:
                if mw_c not in settled.columns:
                    continue
                mws = settled[mw_c].to_numpy(dtype=float)
                net = mws * sp - np.abs(mws) * s_fees
                tot = round(float(net.sum()), 2)
                summary[k]["settled_days"] = n_days
                summary[k]["net_pnl"] = tot
                summary[k]["win_rate"] = round(float((net[mws != 0] > 0).mean()), 3) if (mws != 0).any() else None
                if tot > best_pnl:
                    best_pnl = tot
                    best_name = summary[k]["name"]
            summary["leader"] = best_name

    CHAL_SUM_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHAL_SUM_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Updated shadow challenger summary -> %s", CHAL_SUM_PATH)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Shadow challenger runner.")
    parser.add_argument("--mode", choices=("train", "run", "all"), default="run")
    parser.add_argument("--target-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()
    if args.mode in ("train", "all"):
        train_challengers()
    if args.mode in ("run", "all"):
        run_shadow_prediction(args.target_date)


if __name__ == "__main__":
    main()
