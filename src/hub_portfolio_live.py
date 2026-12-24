"""Full 4-Hub MISO Virtual Portfolio: local weather, Risk-Parity weighting & live tracking.

Hubs (0 extra MISO API calls — all in the same DA/RT CSV reports):
  - MINN.HUB      (Upper Midwest — uses our MSP + 4-station corridor weather)
  - ILLINOIS.HUB  (Central MISO  — uses Chicago weather + hub-specific DA/RT lags)
  - INDIANA.HUB   (Eastern MISO  — uses Indianapolis weather + hub-specific DA/RT lags)
  - LOUISIANA.HUB (MISO South    — uses New Orleans weather + hub-specific DA/RT lags)

Also includes strictly leak-free solar + generation outages from MISO MOM
and evaluates:
  - Equal-weight 4-hub portfolio (0.25 MW each = 1.0 MW total)
  - Inverse-volatility / Risk-Parity 4-hub portfolio (D-2 trailing 30d std, sums to 1.0 MW)
  - Dynamic vol-fee: clip($0.50 + $0.04 * max(0, D-2_std - $15), $0.50, $5.00)

Modes:
  --mode backtest   Run 540-day leak-free OOS backtest & save reports/portfolio_4hub_*.{parquet,json}
  --mode train      Fit full models to models/hub_{slug}_{p50,clf}.joblib
  --mode run        Log latest day's live 4-hub bids & settle past days
  --mode all        backtest + train + run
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
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from features import EST_TZ, _align_load_forecast, _compute_cutoff_utc, _pivot_weather
from shadow_challenger import HGB_CLF_PARAMS, HGB_REG_PARAMS, MODELS_DIR, REPORTS_DIR, TAIL_THRESHOLD, _attach_solar_outages

HUB_SPECS: tuple[tuple[str, str, str], ...] = (
    ("MINN.HUB", "minn", "msp"),
    ("ILLINOIS.HUB", "il", "chicago"),
    ("INDIANA.HUB", "in", "indy"),
    ("LOUISIANA.HUB", "la", "nola"),
)
HUB_DA_PATH = Path("data/raw/miso/research_hubs/da_hourly_lmp.parquet")
HUB_RT_PATH = Path("data/raw/miso/research_hubs/rt_hourly_lmp.parquet")
HUB_WX_HIST = Path("data/raw/weather/hubs_weather_historical.parquet")
HUB_WX_LIVE = Path("data/raw/weather/hubs_weather_forecast_latest.parquet")
P4_DAILY_PATH = REPORTS_DIR / "portfolio_4hub_daily.parquet"
P4_SUM_PATH = REPORTS_DIR / "portfolio_4hub_summary.json"
P4_LOG_PATH = REPORTS_DIR / "portfolio_4hub_log.parquet"
P4_META_PATH = MODELS_DIR / "hub_portfolio_meta.json"

logger = logging.getLogger(__name__)


def _dynamic_fee(l2std: np.ndarray | pd.Series | float) -> np.ndarray:
    arr = np.asarray(l2std, dtype=float)
    return np.clip(0.50 + 0.04 * np.maximum(0.0, arr - 15.0), 0.50, 5.00)


def _load_hub_wx() -> pd.DataFrame:
    parts = []
    if HUB_WX_HIST.exists():
        p = pd.read_parquet(HUB_WX_HIST)
        p["interval_start"] = pd.to_datetime(p["interval_start"], utc=True)
        parts.append(p)
    if HUB_WX_LIVE.exists():
        p = pd.read_parquet(HUB_WX_LIVE)
        p["interval_start"] = pd.to_datetime(p["interval_start"], utc=True)
        parts.append(p)
    if not parts:
        return pd.DataFrame(columns=["interval_start"])
    return pd.concat(parts, ignore_index=True).drop_duplicates("interval_start", keep="last").sort_values("interval_start")


def _build_hub_frame(hub: str, city: str, hubs_raw: pd.DataFrame, shared: pd.DataFrame, hub_wx: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = hubs_raw[hubs_raw["Location"] == hub].sort_values("ts").reset_index(drop=True)
    df = df.rename(columns={"ts": "interval_start"})
    df["operating_date"] = df["interval_start"].dt.tz_convert(EST_TZ).dt.date
    df["est_he"] = df["interval_start"].dt.tz_convert(EST_TZ).dt.hour + 1
    df["cutoff_utc"] = _compute_cutoff_utc(df["operating_date"])

    # Strictly leak-free hub-specific lags
    for lag in (24, 48, 72, 168):
        df[f"h_da_lag{lag}"] = df["da_lmp"].shift(lag)
        df[f"h_mec_lag{lag}"] = df["da_mec"].shift(lag)
        df[f"h_mcc_lag{lag}"] = df["da_mcc"].shift(lag)
    df["h_da_diff_24_48"] = df["h_da_lag24"] - df["h_da_lag48"]
    for lag in (48, 72, 168):
        df[f"h_rt_lag{lag}"] = df["rt_lmp"].shift(lag)
        df[f"h_dart_lag{lag}"] = df["dart"].shift(lag)
    df["h_dart_r24_l48"] = df["dart"].shift(48).rolling(24).mean()
    df["h_dart_r168_l48"] = df["dart"].shift(48).rolling(168).mean()
    df["h_dart_std24_l48"] = df["dart"].shift(48).rolling(24).std()

    # Merge shared MISO load/calendar + solar/outages
    df = df.merge(shared, on="interval_start", how="left")
    # Merge local city weather (IL/IN/LA) or MSP already in shared
    local_cols: list[str] = []
    if city != "msp" and not hub_wx.empty:
        c_cols = [c for c in hub_wx.columns if c.startswith(f"{city}_")]
        if c_cols:
            df = df.merge(hub_wx[["interval_start"] + c_cols], on="interval_start", how="left")
            df[f"{city}_temp_diff_24h"] = df[f"{city}_temp_c"].diff(24)
            df[f"{city}_hdd"] = (65.0 - (df[f"{city}_temp_c"] * 9.0 / 5.0 + 32.0)).clip(lower=0.0)
            df[f"{city}_cdd"] = ((df[f"{city}_temp_c"] * 9.0 / 5.0 + 32.0) - 65.0).clip(lower=0.0)
            local_cols = c_cols + [f"{city}_temp_diff_24h", f"{city}_hdd", f"{city}_cdd"]

    # Calendar cyclical
    df["hour_sin"] = np.sin(2 * np.pi * df["est_he"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["est_he"] / 24.0)
    dow = pd.to_datetime(df["operating_date"]).dt.dayofweek
    df["dow"] = dow
    df["is_weekend"] = (dow >= 5).astype(int)
    df["month"] = pd.to_datetime(df["operating_date"]).dt.month

    base_shared_cols = [c for c in shared.columns if c != "interval_start"]
    fcols = [c for c in df.columns if c.startswith("h_")] + base_shared_cols + local_cols + ["hour_sin", "hour_cos", "dow", "is_weekend", "month"]
    fcols = list(dict.fromkeys(c for c in fcols if c in df.columns and df[c].dtype.kind in "fiu"))
    return df, fcols


def _load_shared_features() -> pd.DataFrame:
    base = pd.read_parquet("data/processed/features_hourly.parquet").sort_values("interval_start").reset_index(drop=True)
    base["interval_start"] = pd.to_datetime(base["interval_start"], utc=True)
    base, so_cols = _attach_solar_outages(base)
    keep = [
        c for c in base.columns
        if c in so_cols or (any(k in c for k in ("lf_", "wind_", "msp_", "fargo_", "sioux_falls_", "worthington_", "mason_city_")) and base[c].dtype.kind in "fiu")
    ]
    return base[["interval_start"] + sorted(set(keep))].drop_duplicates("interval_start", keep="last")


def _load_hubs_raw() -> pd.DataFrame:
    da = pd.read_parquet(HUB_DA_PATH)
    rt = pd.read_parquet(HUB_RT_PATH)
    da["ts"] = pd.to_datetime(da["Interval Start"], utc=True)
    rt["ts"] = pd.to_datetime(rt["Interval Start"], utc=True)
    m = da[["ts", "Location", "LMP", "Energy", "Congestion", "Loss"]].rename(
        columns={"LMP": "da_lmp", "Energy": "da_mec", "Congestion": "da_mcc", "Loss": "da_mlc"}
    ).drop_duplicates(["ts", "Location"], keep="last").merge(
        rt[["ts", "Location", "LMP"]].rename(columns={"LMP": "rt_lmp"}).drop_duplicates(["ts", "Location"], keep="last"),
        on=["ts", "Location"],
        how="left",
    )
    m["dart"] = m["da_lmp"] - m["rt_lmp"]
    return m


def _compute_rp_weights(daily_std_df: pd.DataFrame, hubs: list[str]) -> pd.DataFrame:
    """Strictly leak-free D-2 trailing 30d inverse-volatility weights summing to 1.0."""
    lag_vol = daily_std_df[hubs].shift(2).rolling(30, min_periods=5).mean()
    lag_vol = lag_vol.fillna(lag_vol.median()).clip(lower=1.0)
    inv_vol = 1.0 / lag_vol
    weights = inv_vol.div(inv_vol.sum(axis=1), axis=0)
    return weights.fillna(1.0 / len(hubs))


def run_backtest_and_train(do_backtest: bool = True, do_train: bool = True) -> None:
    hubs_raw = _load_hubs_raw()
    shared = _load_shared_features()
    hub_wx = _load_hub_wx()

    hub_names = [h for h, _, _ in HUB_SPECS]
    daily_dyn: dict[str, pd.Series] = {}
    daily_flat: dict[str, pd.Series] = {}
    daily_std: dict[str, pd.Series] = {}
    hub_stats: dict[str, dict] = {}
    meta: dict[str, list[str]] = {}

    for hub, slug, city in HUB_SPECS:
        df, fcols = _build_hub_frame(hub, city, hubs_raw, shared, hub_wx)
        df_tr = df.dropna(subset=["dart", "h_da_lag168", "h_rt_lag48"]).reset_index(drop=True)
        meta[slug] = fcols
        logger.info("%s (%s): %d rows, %d features (local city=%s)", hub, slug, len(df_tr), len(fcols), city)

        if do_backtest:
            dates = sorted(df_tr["operating_date"].unique())
            eval_dates = dates[180:]
            fold_bounds = [eval_dates[i:i + 30] for i in range(0, len(eval_dates), 30)]

            def _fit_fold(td):
                tr = df_tr[df_tr["operating_date"] < td[0]]
                te = df_tr[df_tr["operating_date"].isin(td)].copy()
                y = tr["dart"].to_numpy(dtype=float)
                tail = (np.abs(y) > TAIL_THRESHOLD).astype(int)
                reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(tr[fcols], y)
                clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(tr[fcols], tail)
                te["p50"] = reg.predict(te[fcols])
                te["sp"] = clf.predict_proba(te[fcols])[:, 1]
                return te[["interval_start", "operating_date", "dart", "p50", "sp"]]

            oof = pd.concat(Parallel(n_jobs=-1)(delayed(_fit_fold)(td) for td in fold_bounds), ignore_index=True)
            dd = oof.groupby("operating_date")["dart"].std().reset_index().sort_values("operating_date")
            dd["l2std"] = dd["dart"].shift(2).fillna(dd["dart"].median())
            oof = oof.merge(dd[["operating_date", "l2std"]], on="operating_date", how="left")
            oof["dir"] = np.where((oof["p50"] > 2.0) & (oof["sp"] < 0.15), 1.0,
                                  np.where((oof["p50"] < -5.0) & (oof["sp"] < 0.15), -1.0, 0.0))
            oof["mw"] = oof["dir"] * np.clip(oof["l2std"] / 20.0, 0.5, 1.5)
            oof["pnl_flat"] = oof["mw"] * oof["dart"] - np.abs(oof["mw"]) * 0.50
            oof["pnl_dyn"] = oof["mw"] * oof["dart"] - np.abs(oof["mw"]) * _dynamic_fee(oof["l2std"])

            d_dyn = oof.groupby("operating_date")["pnl_dyn"].sum()
            d_flat = oof.groupby("operating_date")["pnl_flat"].sum()
            d_std = oof.groupby("operating_date")["dart"].std()
            daily_dyn[hub] = d_dyn
            daily_flat[hub] = d_flat
            daily_std[hub] = d_std

            sh_d = float(d_dyn.mean() / d_dyn.std() * np.sqrt(365)) if d_dyn.std() > 0 else 0.0
            dd_d = float((d_dyn.cumsum() - d_dyn.cumsum().cummax()).min())
            hub_stats[hub] = {
                "n_features": len(fcols),
                "city_weather": city,
                "net_dyn": round(float(d_dyn.sum()), 2),
                "sharpe_dyn": round(sh_d, 2),
                "max_dd_dyn": round(dd_d, 2),
                "net_flat": round(float(d_flat.sum()), 2),
            }
            logger.info("  OOS %s | Net(Dyn)=$%+.0f | Sharpe=%.2f | MaxDD=$%+.0f", hub, d_dyn.sum(), sh_d, dd_d)

        if do_train:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            y = df_tr["dart"].to_numpy(dtype=float)
            tail = (np.abs(y) > TAIL_THRESHOLD).astype(int)
            reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **HGB_REG_PARAMS).fit(df_tr[fcols], y)
            clf = HistGradientBoostingClassifier(**HGB_CLF_PARAMS).fit(df_tr[fcols], tail)
            joblib.dump(reg, MODELS_DIR / f"hub_{slug}_p50.joblib")
            joblib.dump(clf, MODELS_DIR / f"hub_{slug}_clf.joblib")
            logger.info("  Saved models/hub_%s_{p50,clf}.joblib", slug)

    if do_train:
        P4_META_PATH.write_text(json.dumps(meta, indent=2) + "\n")

    if do_backtest:
        df_dyn = pd.DataFrame(daily_dyn).fillna(0.0).sort_index()
        df_std = pd.DataFrame(daily_std).fillna(20.0).sort_index()
        rp_w = _compute_rp_weights(df_std, hub_names)

        df_dyn["PORTFOLIO_4HUB_EQ"] = df_dyn[hub_names].mean(axis=1)
        df_dyn["PORTFOLIO_4HUB_RP"] = (df_dyn[hub_names] * rp_w).sum(axis=1)
        # Keep alias for backwards compat with existing dashboard reader
        df_dyn["PORTFOLIO_4HUB"] = df_dyn["PORTFOLIO_4HUB_RP"]
        df_dyn.index = pd.to_datetime(df_dyn.index)
        df_dyn.index.name = "operating_date"
        df_dyn.reset_index().to_parquet(P4_DAILY_PATH, index=False)

        def _pstat(s: pd.Series) -> dict:
            sh = float(s.mean() / s.std() * np.sqrt(365)) if s.std() > 0 else 0.0
            dd = float((s.cumsum() - s.cumsum().cummax()).min())
            return {"net_dyn": round(float(s.sum()), 2), "sharpe_dyn": round(sh, 2), "max_dd_dyn": round(dd, 2)}

        latest_w = {h: round(float(rp_w[h].iloc[-1]), 3) for h in hub_names}
        summary = {
            "hubs": hub_stats,
            "portfolio_4hub_equal_dyn": _pstat(df_dyn["PORTFOLIO_4HUB_EQ"]),
            "portfolio_4hub_rp_dyn": _pstat(df_dyn["PORTFOLIO_4HUB_RP"]),
            "latest_rp_weights": latest_w,
            "days": int(len(df_dyn)),
        }
        P4_SUM_PATH.write_text(json.dumps(summary, indent=2) + "\n")
        logger.info("4-Hub EQUAL  (1 MW tot, DynFee): %s", summary["portfolio_4hub_equal_dyn"])
        logger.info("4-Hub RISK-P (1 MW tot, DynFee): %s | Latest weights: %s", summary["portfolio_4hub_rp_dyn"], latest_w)


def run_live(target_date: date | None = None) -> None:
    if target_date is None:
        target_date = date.today() + timedelta(days=1)
    if not P4_META_PATH.exists():
        logger.warning("Missing %s — skipping live 4-hub prediction", P4_META_PATH)
        return
    meta = json.loads(P4_META_PATH.read_text())
    hubs_raw = _load_hubs_raw()
    hub_wx = _load_hub_wx()
    shared = _load_shared_features()

    # Build target-day placeholder rows for each hub
    est_start = pd.Timestamp(year=target_date.year, month=target_date.month, day=target_date.day, hour=0, tz=EST_TZ)
    target_hours_utc = pd.date_range(est_start, periods=24, freq="h").tz_convert("UTC")

    # Compute current D-2 trailing 30d vol weights for Risk Parity
    hubs_raw["op_date"] = hubs_raw["ts"].dt.tz_convert(EST_TZ).dt.date
    daily_std = hubs_raw.groupby(["op_date", "Location"])["dart"].std().unstack().sort_index()
    d2_cut = target_date - timedelta(days=2)
    hist_std = daily_std[daily_std.index <= d2_cut].tail(30)
    hub_names = [h for h, _, _ in HUB_SPECS]
    vols = {h: float(hist_std[h].mean()) if h in hist_std.columns and hist_std[h].notna().any() else 20.0 for h in hub_names}
    inv_v = {h: 1.0 / max(vols[h], 1.0) for h in hub_names}
    sum_inv = sum(inv_v.values())
    rp_weights = {h: inv_v[h] / sum_inv for h in hub_names}

    # Build live shared feature slice using shadow_challenger._build_target_df (never stale features_hourly!)
    from shadow_challenger import _build_target_df as _sc_build_target_df
    live_shared_slice = _sc_build_target_df(target_date)
    if not live_shared_slice.empty:
        live_shared_slice["interval_start"] = pd.to_datetime(live_shared_slice["interval_start"], utc=True)
        # Overlay live D+1 rows onto shared historical frame so lags/diffs stay continuous
        keep_cols = [c for c in shared.columns if c in live_shared_slice.columns]
        live_part = live_shared_slice[keep_cols].copy()
        shared = pd.concat([shared, live_part], ignore_index=True).drop_duplicates("interval_start", keep="last").sort_values("interval_start").reset_index(drop=True)

    new_rows = []
    # Reuse live MINN.HUB Ensemble (AD · Vol-Sized) directly from challenger_log.parquet (no duplicate hub_minn model)
    chal_log_p = REPORTS_DIR / "challenger_log.parquet"
    if chal_log_p.exists():
        clog = pd.read_parquet(chal_log_p)
        c_t = clog[clog["operating_date"] == target_date.isoformat()].sort_values("est_he")
        if len(c_t) == 24:
            fm_c = float(c_t["fee_mwh"].iloc[0]) if "fee_mwh" in c_t.columns and pd.notna(c_t["fee_mwh"].iloc[0]) else 0.50
            vm_c = float(c_t["ens_vol_mult"].iloc[0]) if "ens_vol_mult" in c_t.columns and pd.notna(c_t["ens_vol_mult"].iloc[0]) else 1.0
            new_rows.append(pd.DataFrame({
                "operating_date": target_date.isoformat(),
                "hub": "MINN.HUB",
                "est_he": c_t["est_he"].astype(int).values,
                "interval_start_utc": pd.to_datetime(c_t["interval_start_utc"], utc=True).values,
                "p50": np.round(c_t["ens_spread_p50"].to_numpy(dtype=float), 2),
                "spike_prob": np.round(c_t["ens_spike_prob"].to_numpy(dtype=float), 4),
                "rp_weight": round(rp_weights["MINN.HUB"], 3),
                "vol_mult": round(vm_c, 2),
                "fee_mwh": round(fm_c, 2),
                "mw_rp": np.round(c_t["ens_mw"].to_numpy(dtype=float) * rp_weights["MINN.HUB"], 3),
            }))

    for hub, slug, city in HUB_SPECS:
        if hub == "MINN.HUB":
            continue
        h_hist = hubs_raw[(hubs_raw["Location"] == hub) & (hubs_raw["ts"] < target_hours_utc.min())].copy()
        ph = pd.DataFrame({"ts": target_hours_utc, "Location": hub, "da_lmp": np.nan, "da_mec": np.nan, "da_mcc": np.nan, "da_mlc": np.nan, "rt_lmp": np.nan, "dart": np.nan, "op_date": target_date})
        h_comb = pd.concat([h_hist, ph], ignore_index=True).sort_values("ts").drop_duplicates(["ts", "Location"], keep="last")
        df, _ = _build_hub_frame(hub, city, h_comb, shared, hub_wx)
        df_t = df[df["interval_start"].isin(target_hours_utc)].sort_values("interval_start")
        if len(df_t) != 24:
            logger.warning("Skipping %s live (%d/24 rows)", hub, len(df_t))
            continue
        fcols = meta[slug]
        nan_frac = float(df_t[fcols].isna().mean().mean())
        if nan_frac > 0.10:
            logger.warning("%s live features have %.1f%% NaNs (check upstream live feeds)", hub, nan_frac * 100)
        reg = joblib.load(MODELS_DIR / f"hub_{slug}_p50.joblib")
        clf = joblib.load(MODELS_DIR / f"hub_{slug}_clf.joblib")
        p50 = reg.predict(df_t[fcols])
        sp = clf.predict_proba(df_t[fcols])[:, 1]

        d2_row = daily_std.loc[daily_std.index == d2_cut, hub] if hub in daily_std.columns else pd.Series(dtype=float)
        l2std = float(d2_row.iloc[0]) if len(d2_row) and pd.notna(d2_row.iloc[0]) else 15.0
        vm = float(np.clip(l2std / 20.0, 0.5, 1.5))
        fee_mwh = float(_dynamic_fee(l2std))
        dir_mw = np.where((p50 > 2.0) & (sp < 0.15), 1.0, np.where((p50 < -5.0) & (sp < 0.15), -1.0, 0.0))
        mw_rp = np.round(dir_mw * vm * rp_weights[hub], 3)

        new_rows.append(pd.DataFrame({
            "operating_date": target_date.isoformat(),
            "hub": hub,
            "est_he": df_t["est_he"].astype(int).values,
            "interval_start_utc": df_t["interval_start"].values,
            "p50": np.round(p50, 2),
            "spike_prob": np.round(sp, 4),
            "rp_weight": round(rp_weights[hub], 3),
            "vol_mult": round(vm, 2),
            "fee_mwh": round(fee_mwh, 2),
            "mw_rp": mw_rp,
        }))

    if new_rows:
        add = pd.concat(new_rows, ignore_index=True)
        if P4_LOG_PATH.exists():
            old = pd.read_parquet(P4_LOG_PATH)
            comb = pd.concat([old, add], ignore_index=True).drop_duplicates(["operating_date", "hub", "est_he"], keep="last")
        else:
            comb = add
        comb.to_parquet(P4_LOG_PATH, index=False)
        logger.info("Logged %d live 4-hub rows for %s -> %s", len(add), target_date, P4_LOG_PATH)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("backtest", "train", "run", "all"), default="all")
    p.add_argument("--target-date", type=date.fromisoformat, default=None)
    args = p.parse_args()
    if args.mode in ("backtest", "train", "all"):
        run_backtest_and_train(do_backtest=args.mode in ("backtest", "all"), do_train=args.mode in ("train", "all"))
    if args.mode in ("run", "all"):
        run_live(args.target_date)


if __name__ == "__main__":
    main()
