"""Build a leak-free hourly feature table for MINN.HUB DA LMP forecasting.

Anti-leakage cutoff rule:
  MISO Day-Ahead bids for operating day D (fixed EST, HE 1..24) close at
  9:30 AM CT / 10:30 AM ET on Day D-1. Every feature row for operating day D
  must only use information available strictly BEFORE D-1 09:30 America/Chicago:
    - Load forecasts: latest MTLF row with `Publish Time <= cutoff_utc`
    - Weather forecasts: Open-Meteo historical/live forecast values for hour H
    - Prior DA LMPs: D-1 (lag 24h) and earlier
    - Prior RT LMPs / DA-RT spreads: D-2 (lag 48h) and earlier

Outputs:
  data/processed/features_hourly.parquet
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

EST_TZ = "Etc/GMT+5"       # Fixed EST (UTC-5 year-round, matches MISO market reports)
CT_TZ = "America/Chicago"

RAW_DA_PATH = Path("data/raw/miso/da_hourly_lmp.parquet")
RAW_RT_PATH = Path("data/raw/miso/rt_hourly_lmp.parquet")
RAW_LF_PATH = Path("data/raw/miso/load_forecast.parquet")
RAW_WX_PATH = Path("data/raw/weather/weather_historical.parquet")
DEFAULT_OUT_PATH = Path("data/processed/features_hourly.parquet")

WIND_STATIONS = ("fargo", "sioux_falls", "worthington", "mason_city")
MSP_VARS = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_10m",
    "wind_speed_80m",
    "wind_speed_100m",
    "wind_gusts_10m",
)
WIND_VARS = (
    "wind_speed_80m",
    "wind_speed_100m",
    "wind_gusts_10m",
    "temperature_2m",
)

# Columns strictly excluded from model feature matrices (targets, IDs, settlement-only).
NON_FEATURE_COLS = {
    "interval_start",
    "interval_end",
    "operating_date",
    "cutoff_utc",
    "location",
    "da_lmp",
    "da_energy",
    "da_congestion",
    "da_loss",
    "rt_lmp",
    "rt_energy",
    "rt_congestion",
    "rt_loss",
    "da_rt_spread",
    "lf_publish_time",
    "lf_file_date",
}

logger = logging.getLogger(__name__)


def _us_federal_holidays(years: set[int]) -> set[date]:
    """Compute standard US federal holidays without external dependencies."""
    holidays: set[date] = set()

    def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        d = date(year, month, 1)
        offset = (weekday - d.weekday()) % 7
        return d + timedelta(days=offset + 7 * (n - 1))

    def last_weekday(year: int, month: int, weekday: int) -> date:
        if month == 12:
            d = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            d = date(year, month + 1, 1) - timedelta(days=1)
        offset = (d.weekday() - weekday) % 7
        return d - timedelta(days=offset)

    for y in years:
        fixed = [
            date(y, 1, 1),    # New Year's Day
            date(y, 6, 19),   # Juneteenth
            date(y, 7, 4),    # Independence Day
            date(y, 11, 11),  # Veterans Day
            date(y, 12, 25),  # Christmas Day
        ]
        for h in fixed:
            holidays.add(h)
            if h.weekday() == 5:
                holidays.add(h - timedelta(days=1))
            elif h.weekday() == 6:
                holidays.add(h + timedelta(days=1))
        holidays.add(nth_weekday(y, 1, 0, 3))   # MLK Day
        holidays.add(nth_weekday(y, 2, 0, 3))   # Presidents Day
        holidays.add(last_weekday(y, 5, 0))     # Memorial Day
        holidays.add(nth_weekday(y, 9, 0, 1))   # Labor Day
        holidays.add(nth_weekday(y, 10, 0, 2))  # Columbus Day
        holidays.add(nth_weekday(y, 11, 3, 4))  # Thanksgiving
    return holidays


def _wind_power_proxy(speed_ms: pd.Series, cut_in: float = 3.0, rated: float = 12.0, cut_out: float = 25.0) -> pd.Series:
    """Simple normalized turbine power-curve proxy in [0, 1] from hub-height m/s."""
    v = speed_ms.astype(float)
    p = ((v - cut_in) / (rated - cut_in)).clip(lower=0.0, upper=1.0) ** 3
    p = p.where((v >= cut_in) & (v <= cut_out), 0.0)
    return p


def _compute_cutoff_utc(operating_dates: pd.Series) -> pd.Series:
    """D-1 09:30 America/Chicago converted to UTC for each MISO operating date D."""
    unique_dates = pd.Series(operating_dates.unique()).dropna()
    mapping: dict[date, pd.Timestamp] = {}
    for d in unique_dates:
        d_prev = d - timedelta(days=1)
        ts_ct = pd.Timestamp(year=d_prev.year, month=d_prev.month, day=d_prev.day, hour=9, minute=30, tz=CT_TZ)
        mapping[d] = ts_ct.tz_convert("UTC")
    return operating_dates.map(mapping)


def _align_load_forecast(target_df: pd.DataFrame, lf_df: pd.DataFrame) -> pd.DataFrame:
    """Join latest MTLF forecast strictly published at or before each row's D-1 cutoff."""
    lf = lf_df.copy()
    lf["Interval Start"] = pd.to_datetime(lf["Interval Start"], utc=True)
    lf["Publish Time"] = pd.to_datetime(lf["Publish Time"], utc=True)

    lf_cols = [c for c in lf.columns if c.endswith("MTLF")]
    keep = ["Interval Start", "Publish Time", "File Date", *lf_cols]
    lf = lf[[c for c in keep if c in lf.columns]].sort_values(["Interval Start", "Publish Time"])

    keys = target_df[["interval_start", "cutoff_utc"]].rename(columns={"interval_start": "Interval Start"})
    merged = keys.merge(lf, on="Interval Start", how="left")
    valid = merged[merged["Publish Time"] <= merged["cutoff_utc"]].copy()
    valid = valid.sort_values(["Interval Start", "Publish Time"]).drop_duplicates(subset=["Interval Start"], keep="last")

    rename_map = {
        "Interval Start": "interval_start",
        "Publish Time": "lf_publish_time",
        "File Date": "lf_file_date",
    }
    for c in lf_cols:
        rename_map[c] = "lf_" + c.lower().replace(" ", "_")

    valid = valid.drop(columns=["cutoff_utc"]).rename(columns=rename_map)

    # Derived regional load share / net load signals
    if "lf_lrz1_mtlf" in valid.columns and "lf_miso_mtlf" in valid.columns:
        valid["lf_lrz1_share"] = valid["lf_lrz1_mtlf"] / valid["lf_miso_mtlf"].replace(0, np.nan)
    return valid


def _pivot_weather(wx_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long Open-Meteo weather table into wide hourly features."""
    wx = wx_df.copy()
    wx["time"] = pd.to_datetime(wx["time"], utc=True)
    wx = wx.drop_duplicates(subset=["station", "time"], keep="last")

    parts: list[pd.DataFrame] = []

    msp = wx[wx["station"] == "msp"].set_index("time")[[c for c in MSP_VARS if c in wx.columns]]
    msp = msp.add_prefix("msp_")
    if "msp_temperature_2m" in msp.columns:
        msp["msp_temp_f"] = msp["msp_temperature_2m"] * 9.0 / 5.0 + 32.0
        msp["msp_hdd"] = (65.0 - msp["msp_temp_f"]).clip(lower=0.0)
        msp["msp_cdd"] = (msp["msp_temp_f"] - 65.0).clip(lower=0.0)
    parts.append(msp)

    power_cols: list[str] = []
    speed100_cols: list[str] = []
    for st in WIND_STATIONS:
        sub = wx[wx["station"] == st].set_index("time")[[c for c in WIND_VARS if c in wx.columns]]
        sub = sub.add_prefix(f"{st}_")
        s100_col = f"{st}_wind_speed_100m"
        if s100_col in sub.columns:
            p_col = f"{st}_wind_power_proxy"
            sub[p_col] = _wind_power_proxy(sub[s100_col])
            speed100_cols.append(s100_col)
            power_cols.append(p_col)
        parts.append(sub)

    wide = pd.concat(parts, axis=1).sort_index()
    if speed100_cols:
        wide["wind_corridor_speed100_mean"] = wide[speed100_cols].mean(axis=1)
        wide["wind_corridor_speed100_max"] = wide[speed100_cols].max(axis=1)
    if power_cols:
        wide["wind_corridor_power_mean"] = wide[power_cols].mean(axis=1)
        wide["wind_corridor_power_std"] = wide[power_cols].std(axis=1)

    wide.index.name = "interval_start"
    return wide.reset_index()


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ct = out["interval_start"].dt.tz_convert(CT_TZ)
    est = out["interval_start"].dt.tz_convert(EST_TZ)

    out["ct_hour"] = ct.dt.hour
    out["est_he"] = est.dt.hour + 1
    out["day_of_week"] = ct.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = ct.dt.month
    out["day_of_year"] = ct.dt.dayofyear
    out["is_dst"] = ct.apply(lambda t: int(bool(t.dst())))

    years = set(ct.dt.year.unique())
    holidays = _us_federal_holidays(years)
    out["is_holiday"] = ct.dt.date.isin(holidays).astype(int)

    # MISO Peak hours heuristic: HE 8..23 (7am-11pm EST) non-weekend non-holiday
    out["is_peak_hour"] = (
        (out["est_he"].between(8, 23))
        & (out["is_weekend"] == 0)
        & (out["is_holiday"] == 0)
    ).astype(int)

    # Cyclical encodings
    out["ct_hour_sin"] = np.sin(2.0 * np.pi * out["ct_hour"] / 24.0)
    out["ct_hour_cos"] = np.cos(2.0 * np.pi * out["ct_hour"] / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25)
    return out


def _add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly leak-free lags & rolling stats on a regular hourly grid."""
    out = df.sort_values("interval_start").reset_index(drop=True)

    # Reindex to strictly hourly UTC timeline for exact 24h / 48h / 168h shifts
    full_idx = pd.date_range(out["interval_start"].min(), out["interval_start"].max(), freq="h", tz="UTC")
    g = out.set_index("interval_start").reindex(full_idx)

    # DA lags: D-1 (24h) is cleared before D-1 09:30 CT cutoff
    for col in ("da_lmp", "da_energy", "da_congestion", "da_loss"):
        for lag in (24, 48, 168):
            g[f"{col}_lag_{lag}h"] = g[col].shift(lag)

    # DA rolling stats strictly ending at D-1 (shift by 24h before rolling)
    da_s24 = g["da_lmp"].shift(24)
    g["da_lmp_roll_mean_24h"] = da_s24.rolling(24, min_periods=12).mean()
    g["da_lmp_roll_std_24h"] = da_s24.rolling(24, min_periods=12).std()
    g["da_lmp_roll_min_24h"] = da_s24.rolling(24, min_periods=12).min()
    g["da_lmp_roll_max_24h"] = da_s24.rolling(24, min_periods=12).max()
    g["da_lmp_roll_mean_168h"] = da_s24.rolling(168, min_periods=48).mean()
    g["da_lmp_roll_std_168h"] = da_s24.rolling(168, min_periods=48).std()
    g["da_cong_roll_mean_24h"] = g["da_congestion"].shift(24).rolling(24, min_periods=12).mean()

    # RT & DA-RT spread lags: strictly D-2 (48h) and earlier!
    g["rt_lmp_lag_48h"] = g["rt_lmp"].shift(48)
    g["rt_lmp_lag_168h"] = g["rt_lmp"].shift(168)
    g["da_rt_spread_lag_48h"] = g["da_rt_spread"].shift(48)
    g["da_rt_spread_lag_168h"] = g["da_rt_spread"].shift(168)

    rt_s48 = g["rt_lmp"].shift(48)
    g["rt_lmp_roll_mean_24h_lag48"] = rt_s48.rolling(24, min_periods=12).mean()
    g["rt_lmp_roll_std_24h_lag48"] = rt_s48.rolling(24, min_periods=12).std()
    g["da_rt_spread_roll_mean_168h_lag48"] = g["da_rt_spread"].shift(48).rolling(168, min_periods=48).mean()

    # Keep only actual target timestamps present in `out`
    g.index.name = "interval_start"
    result = g.loc[out["interval_start"]].reset_index()

    # Weather / load ramps (forecasted values for Day D vs Day D-1 / prior hour)
    if "lf_lrz1_mtlf" in result.columns:
        result["lf_lrz1_ramp_1h"] = result["lf_lrz1_mtlf"].diff(1)
    if "msp_temperature_2m" in result.columns:
        result["msp_temp_diff_24h"] = result["msp_temperature_2m"].diff(24)
    if "wind_corridor_power_mean" in result.columns:
        result["wind_corridor_power_diff_24h"] = result["wind_corridor_power_mean"].diff(24)

    return result


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def build_features(
    da_path: Path = RAW_DA_PATH,
    rt_path: Path = RAW_RT_PATH,
    lf_path: Path = RAW_LF_PATH,
    wx_path: Path = RAW_WX_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> pd.DataFrame:
    da = pd.read_parquet(da_path)
    da["Interval Start"] = pd.to_datetime(da["Interval Start"], utc=True)
    da["Interval End"] = pd.to_datetime(da["Interval End"], utc=True)
    da = da.rename(
        columns={
            "Interval Start": "interval_start",
            "Interval End": "interval_end",
            "Location": "location",
            "LMP": "da_lmp",
            "Energy": "da_energy",
            "Congestion": "da_congestion",
            "Loss": "da_loss",
        }
    )
    da = da[["interval_start", "interval_end", "location", "da_lmp", "da_energy", "da_congestion", "da_loss"]]
    da = da.sort_values("interval_start").drop_duplicates(subset=["interval_start"], keep="last").reset_index(drop=True)

    # Operating date in fixed EST (matches MISO market day) and D-1 09:30 CT cutoff
    da["operating_date"] = da["interval_start"].dt.tz_convert(EST_TZ).dt.date
    da["cutoff_utc"] = _compute_cutoff_utc(da["operating_date"])

    # Settlement-only RT prices
    rt = pd.read_parquet(rt_path)
    rt["Interval Start"] = pd.to_datetime(rt["Interval Start"], utc=True)
    rt = rt.rename(
        columns={
            "Interval Start": "interval_start",
            "LMP": "rt_lmp",
            "Energy": "rt_energy",
            "Congestion": "rt_congestion",
            "Loss": "rt_loss",
        }
    )
    rt = rt[["interval_start", "rt_lmp", "rt_energy", "rt_congestion", "rt_loss"]]
    rt = rt.drop_duplicates(subset=["interval_start"], keep="last")
    df = da.merge(rt, on="interval_start", how="left")
    df["da_rt_spread"] = df["da_lmp"] - df["rt_lmp"]

    # Leak-free MTLF load forecast join
    lf = pd.read_parquet(lf_path)
    lf_aligned = _align_load_forecast(df, lf)
    df = df.merge(lf_aligned, on="interval_start", how="left")

    # Sanity assertion: never allow a load forecast published after cutoff
    if "lf_publish_time" in df.columns:
        bad = (df["lf_publish_time"].notna() & (df["lf_publish_time"] > df["cutoff_utc"])).sum()
        if bad > 0:
            raise AssertionError(f"LEAKAGE DETECTED: {bad} rows have lf_publish_time > cutoff_utc")

    # Wide weather forecast join
    wx = pd.read_parquet(wx_path)
    wx_wide = _pivot_weather(wx)
    df = df.merge(wx_wide, on="interval_start", how="left")

    # Calendar + lags/rolling
    df = _add_calendar_features(df)
    df = _add_lag_and_rolling_features(df)

    # Save
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    feat_cols = get_feature_columns(df)
    logger.info(
        "Saved %s | rows=%d | total_cols=%d | feature_cols=%d | %s -> %s",
        out_path,
        len(df),
        df.shape[1],
        len(feat_cols),
        df["interval_start"].min(),
        df["interval_start"].max(),
    )
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free feature table for MINN.HUB DA LMP forecasting.")
    parser.add_argument("--da-path", type=Path, default=RAW_DA_PATH)
    parser.add_argument("--rt-path", type=Path, default=RAW_RT_PATH)
    parser.add_argument("--lf-path", type=Path, default=RAW_LF_PATH)
    parser.add_argument("--wx-path", type=Path, default=RAW_WX_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    build_features(args.da_path, args.rt_path, args.lf_path, args.wx_path, args.out_path)


if __name__ == "__main__":
    main()
