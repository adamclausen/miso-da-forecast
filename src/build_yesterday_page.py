"""Build the daily plain-English morning debrief page `docs/yesterday.html`.

Linked from "Inspect results ▸" on the Live Cockpit's YESTERDAY tile and auto-rebuilt
each morning by `build_dashboard.py`. Explains *why* yesterday settled the way it did
by comparing real grid/weather drivers (wind, solar, load, outages, temp, MEC vs. MCC,
and neighboring hubs) against the day prior — zero LLM timeout risk, 100% grounded in data.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
REPORTS_DIR = Path("reports")
DOCS_DIR = Path("docs")


def _latest_by_ts(df: pd.DataFrame, ts_col: str = "Interval Start") -> pd.DataFrame:
    out = df.copy()
    out["ts"] = pd.to_datetime(out[ts_col], utc=True, errors="coerce")
    out = out.dropna(subset=["ts"])
    if "Publish Time" in out.columns:
        out["pub"] = pd.to_datetime(out["Publish Time"], utc=True, errors="coerce")
        out = out.sort_values(["ts", "pub"]).drop_duplicates(subset=["ts"], keep="last")
    else:
        out = out.drop_duplicates(subset=["ts"], keep="last")
    return out.sort_values("ts")


def _fmt_signed(v: float, prefix: str = "$") -> str:
    sign = "+" if v > 0 else ("−" if v < 0 else "")
    return f"{sign}{prefix}{abs(v):,.2f}"


def _impact_tag(pct: float | None, abs_diff: float, thresh_hi: float, thresh_mid: float) -> tuple[str, str]:
    val = abs(pct) if pct is not None else abs(abs_diff)
    if val >= thresh_hi:
        return ("Big Move", "t-hi")
    if val >= thresh_mid:
        return ("Moderate", "t-mid")
    return ("Steady", "t-low")


def _day_stats(df: pd.DataFrame, date_str: str, col: str) -> tuple[float, float, float]:
    sub = df[df["d"] == date_str][col].dropna()
    if sub.empty:
        return (0.0, 0.0, 0.0)
    return (float(sub.mean()), float(sub.min()), float(sub.max()))


def build_yesterday_page(
    data_dir: Path = DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    docs_dir: Path = DOCS_DIR,
) -> Path:
    da = _latest_by_ts(pd.read_parquet(data_dir / "raw/miso/da_hourly_lmp.parquet"))
    rt = _latest_by_ts(pd.read_parquet(data_dir / "raw/miso/rt_hourly_lmp.parquet"))
    wf = _latest_by_ts(pd.read_parquet(data_dir / "raw/miso/wind_forecast.parquet"))
    sf = _latest_by_ts(pd.read_parquet(data_dir / "raw/miso/solar_forecast.parquet"))
    lf = _latest_by_ts(pd.read_parquet(data_dir / "raw/miso/load_forecast.parquet"))
    out_df = _latest_by_ts(pd.read_parquet(data_dir / "raw/miso/outages_forecast.parquet"))

    for frame in (da, rt, wf, sf, lf, out_df):
        frame["d"] = frame["ts"].dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d")

    # Weather (KMSP temperature in F)
    wx_path = data_dir / "raw/weather/weather_historical.parquet"
    wx = pd.DataFrame()
    if wx_path.exists():
        wx = pd.read_parquet(wx_path)
        tcol = next((c for c in wx.columns if "time" in c.lower() or "start" in c.lower() or "date" in c.lower()), None)
        temp_col = next((c for c in wx.columns if "temp" in c.lower()), None)
        if tcol and temp_col:
            wx["ts"] = pd.to_datetime(wx[tcol], utc=True, errors="coerce")
            wx = wx.dropna(subset=["ts"])
            wx["d"] = wx["ts"].dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d")
            # If Celsius (MSP winter typically < 25C), convert to F for intuitive reading
            wx["temp_f"] = wx[temp_col].astype(float)
            if "msp" in wx.columns or wx["temp_f"].median() < 35:
                if "station" in wx.columns:
                    msp_sub = wx[wx["station"].astype(str).str.lower().str.contains("msp")]
                    if not msp_sub.empty:
                        wx = msp_sub.copy()
                if wx["temp_f"].median() < 35:
                    wx["temp_f"] = wx["temp_f"] * 9.0 / 5.0 + 32.0

    # Pick latest settled operating date from challenger_log
    cl = pd.read_parquet(reports_dir / "challenger_log.parquet")
    cl["operating_date"] = cl["operating_date"].astype(str).str[:10]
    cl["ts"] = pd.to_datetime(cl["interval_start_utc"], utc=True, errors="coerce")

    merged = cl.merge(
        da[["ts", "LMP", "Energy", "Congestion", "Loss"]].rename(
            columns={"LMP": "da", "Energy": "da_mec", "Congestion": "da_mcc", "Loss": "da_mlc"}
        ),
        on="ts", how="left",
    ).merge(
        rt[["ts", "LMP", "Energy", "Congestion", "Loss"]].rename(
            columns={"LMP": "rt", "Energy": "rt_mec", "Congestion": "rt_mcc", "Loss": "rt_mlc"}
        ),
        on="ts", how="left",
    )
    merged["spread"] = merged["da"] - merged["rt"]
    merged["d_mec"] = merged["da_mec"] - merged["rt_mec"]
    merged["d_mcc"] = merged["da_mcc"] - merged["rt_mcc"]
    settled = merged[merged["rt"].notna()].copy()
    dates = sorted(settled["operating_date"].unique())
    yday = dates[-1]
    prev_day = (pd.Timestamp(yday) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    g = settled[settled["operating_date"] == yday].sort_values("ts").copy()
    g["hr_lbl"] = g["ts"].dt.tz_convert("America/Chicago").dt.strftime("%H:%M")
    fee = float(g["fee_mwh"].iloc[0]) if "fee_mwh" in g.columns and g["fee_mwh"].notna().any() else 0.50
    vol_mult = float(g["ens_vol_mult"].iloc[0]) if "ens_vol_mult" in g.columns and g["ens_vol_mult"].notna().any() else 1.0
    l2std = float(g["ens_l2std"].iloc[0]) if "ens_l2std" in g.columns and g["ens_l2std"].notna().any() else 0.0

    # Per-model P&L and win rates for yesterday
    def _mstats(mw_col: str) -> tuple[float, int, float]:
        mw = g[mw_col].fillna(0.0).to_numpy(dtype=float)
        sp = g["spread"].to_numpy(dtype=float)
        pnl = mw * sp - np.abs(mw) * fee
        act = mw != 0
        hrs = int(act.sum())
        wr = float((pnl[act] > 0).mean() * 100.0) if hrs > 0 else 0.0
        return (float(pnl.sum()), hrs, wr)

    a_pnl, a_hrs, a_wr = _mstats("a_mw")
    d_pnl, d_hrs, d_wr = _mstats("d_mw")
    e_pnl, e_hrs, e_wr = _mstats("ens_mw")
    inc_pnl = float((g["spread"] - fee).sum())
    inc_hrs_pos = int((g["spread"] > 0).sum())
    avg_spread = float(g["spread"].mean())
    sum_spread = float(g["spread"].sum())
    sum_mec = float(g["d_mec"].sum())
    sum_mcc = float(g["d_mcc"].sum())

    # Compare physical drivers: yesterday vs. prior day
    lcol = "LRZ1 MTLF" if "LRZ1 MTLF" in lf.columns else "MISO MTLF"
    w_cur = _day_stats(wf, yday, "North")
    w_prv = _day_stats(wf, prev_day, "North")
    s_cur = _day_stats(sf, yday, "North")
    s_prv = _day_stats(sf, prev_day, "North")
    l_cur = _day_stats(lf, yday, lcol)
    l_prv = _day_stats(lf, prev_day, lcol)
    o_f_cur = _day_stats(out_df, yday, "Forced Outages MW") if "Forced Outages MW" in out_df.columns else (0, 0, 0)
    o_f_prv = _day_stats(out_df, prev_day, "Forced Outages MW") if "Forced Outages MW" in out_df.columns else (0, 0, 0)
    o_u_cur = _day_stats(out_df, yday, "Unplanned Outages MW") if "Unplanned Outages MW" in out_df.columns else (0, 0, 0)
    o_u_prv = _day_stats(out_df, prev_day, "Unplanned Outages MW") if "Unplanned Outages MW" in out_df.columns else (0, 0, 0)
    t_cur = _day_stats(wx, yday, "temp_f") if not wx.empty and "temp_f" in wx.columns else (0, 0, 0)
    t_prv = _day_stats(wx, prev_day, "temp_f") if not wx.empty and "temp_f" in wx.columns else (0, 0, 0)

    def _pct(cur: float, prv: float) -> float | None:
        return ((cur - prv) / prv * 100.0) if prv > 0 else None

    w_pct = _pct(w_cur[0], w_prv[0])
    s_pct = _pct(s_cur[2], s_prv[2])
    l_pct = _pct(l_cur[0], l_prv[0])
    of_diff = (o_f_cur[0] + o_u_cur[0]) - (o_f_prv[0] + o_u_prv[0])
    of_pct = _pct(o_f_cur[0] + o_u_cur[0], o_f_prv[0] + o_u_prv[0])
    t_diff = t_cur[0] - t_prv[0]

    # Neighboring hubs average spread for "local vs Midwest-wide" check
    hub_spreads: dict[str, float] = {"MINN.HUB": avg_spread}
    rh_da_p = data_dir / "raw/miso/research_hubs/da_hourly_lmp.parquet"
    rh_rt_p = data_dir / "raw/miso/research_hubs/rt_hourly_lmp.parquet"
    if rh_da_p.exists() and rh_rt_p.exists():
        hda = pd.read_parquet(rh_da_p)
        hrt = pd.read_parquet(rh_rt_p)
        hda["ts"] = pd.to_datetime(hda["Interval Start"], utc=True, errors="coerce")
        hrt["ts"] = pd.to_datetime(hrt["Interval Start"], utc=True, errors="coerce")
        hda["d"] = hda["ts"].dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d")
        hrt["d"] = hrt["ts"].dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d")
        hm = hda[hda["d"] == yday][["Location", "ts", "LMP"]].merge(
            hrt[hrt["d"] == yday][["Location", "ts", "LMP"]],
            on=["Location", "ts"], suffixes=("_da", "_rt"),
        )
        for hub in ("ILLINOIS.HUB", "INDIANA.HUB"):
            sub = hm[hm["Location"] == hub]
            if not sub.empty:
                hub_spreads[hub] = float((sub["LMP_da"] - sub["LMP_rt"]).mean())

    # Build plain-English morning story!
    if avg_spread > 1.0:
        mood, mood_cls = "FAVORABLE DAY", "b-green"
        lead = f"Day-Ahead cleared above Real-Time on average (<b>{_fmt_signed(avg_spread)}/MWh</b>, {inc_hrs_pos}/24 hours green for INC)."
    elif avg_spread < -1.0:
        mood, mood_cls = "TOUGH DAY (RT HOT)", "b-red"
        lead = f"Real-Time ran hotter than Day-Ahead (<b>{_fmt_signed(avg_spread)}/MWh</b> avg spread, only {inc_hrs_pos}/24 hours green for INC)."
    else:
        mood, mood_cls = "FLAT / CHOPPY DAY", "b-amber"
        lead = f"Day-Ahead and Real-Time finished almost dead even (<b>{_fmt_signed(avg_spread)}/MWh</b> avg spread, {inc_hrs_pos}/24 hours green for INC) — mostly a fee-drag scratch."

    # Was it system-wide energy (MEC) or local MN congestion (MCC)?
    if abs(sum_mec) >= abs(sum_mcc) * 1.4:
        drv_scope = f"Almost all of the move came from <b>system-wide energy prices</b> (<code>{_fmt_signed(sum_mec)}</code> energy vs. <code>{_fmt_signed(sum_mcc)}</code> local Minnesota congestion)."
    elif abs(sum_mcc) >= abs(sum_mec) * 1.4:
        drv_scope = f"The main story was <b>local Minnesota transmission congestion</b> (<code>{_fmt_signed(sum_mcc)}</code> congestion vs. <code>{_fmt_signed(sum_mec)}</code> energy) rather than a broad Midwest swing."
    else:
        drv_scope = f"It was a <b>mix of both</b> system-wide energy (<code>{_fmt_signed(sum_mec)}</code>) and local Minnesota congestion (<code>{_fmt_signed(sum_mcc)}</code>)."

    # Biggest physical change sentence
    driver_notes = []
    if w_pct is not None and abs(w_pct) >= 20:
        verb = "dropped sharply" if w_pct < 0 else "surged"
        driver_notes.append(f"MISO North wind <b>{verb} {abs(w_pct):.0f}%</b> ({w_prv[0]:,.0f} → {w_cur[0]:,.0f} MW)")
    else:
        driver_notes.append(f"wind stayed fairly steady ({w_cur[0]:,.0f} MW avg)")

    if l_pct is not None and abs(l_pct) >= 6:
        verb = "jumped" if l_pct > 0 else "eased"
        driver_notes.append(f"Minnesota demand <b>{verb} {abs(l_pct):.0f}%</b> ({l_prv[0]:,.0f} → {l_cur[0]:,.0f} MW)")
    else:
        driver_notes.append("load was inline with the day before")

    if abs(of_diff) >= 600:
        verb = "climbed" if of_diff > 0 else "fell"
        driver_notes.append(f"forced/unplanned outages <b>{verb} by {abs(of_diff):,.0f} MW</b>")
    else:
        driver_notes.append("outages were calm")

    if abs(t_diff) >= 8:
        verb = "colder" if t_diff < 0 else "warmer"
        driver_notes.append(f"Twin Cities temps ran <b>{abs(t_diff):.0f}&deg;F {verb}</b> ({t_cur[0]:.0f}&deg;F avg)")

    phys_sent = "Comparing against " + prev_day + ": " + ", ".join(driver_notes) + "."

    # Model verdict sentence
    best_name, best_pnl = max(
        [("Model A", a_pnl), ("Model D", d_pnl), ("Ensemble (AD)", e_pnl)],
        key=lambda x: x[1],
    )
    vs_inc = e_pnl - inc_pnl
    vs_word = "beat" if vs_inc >= 0 else "trailed"
    model_sent = (
        f"<b>{best_name}</b> led the day at <b>{_fmt_signed(best_pnl)}</b>. "
        f"Our lead <b>Ensemble</b> sized at <b>{vol_mult:.2f} MW</b> (from D&minus;2 swings of ${l2std:.2f}) "
        f"and finished <b>{_fmt_signed(e_pnl)}</b> — {vs_word} blind <code>Always INC</code> ({_fmt_signed(inc_pnl)}) by <b>{_fmt_signed(abs(vs_inc))}</b>."
    )

    # Regional check line
    reg_parts = [f"<b>{h.replace('.HUB','')}</b>: {_fmt_signed(v)}/MWh" for h, v in hub_spreads.items()]
    reg_line = " &nbsp;&middot;&nbsp; ".join(reg_parts)
    if len(hub_spreads) >= 3 and all(v < -1 for v in hub_spreads.values()):
        reg_note = "All 3 Midwest hubs moved red together &mdash; broad regional move, not a MN fluke."
    elif len(hub_spreads) >= 3 and all(v > 1 for v in hub_spreads.values()):
        reg_note = "All 3 Midwest hubs finished green together &mdash; broad Day-Ahead cushion."
    else:
        reg_note = "Hubs diverged &mdash; local weather, wind, or congestion drove differences."

    # Driver table rows
    driver_rows = [
        ("MISO North Wind", f"{w_cur[0]:,.0f} MW avg (low {w_cur[1]:,.0f})", f"{w_prv[0]:,.0f} MW", f"{w_pct:+.0f}%" if w_pct is not None else "n/a", *_impact_tag(w_pct, 0, 25, 12)),
        ("MISO North Solar (peak)", f"{s_cur[2]:,.0f} MW", f"{s_prv[2]:,.0f} MW", f"{s_pct:+.0f}%" if s_pct is not None else "n/a", *_impact_tag(s_pct, 0, 30, 15)),
        ("Minnesota Load (LRZ1)", f"{l_cur[0]:,.0f} MW avg (peak {l_cur[2]:,.0f})", f"{l_prv[0]:,.0f} MW", f"{l_pct:+.1f}%" if l_pct is not None else "n/a", *_impact_tag(l_pct, 0, 8, 4)),
        ("Forced + Unplanned Outages", f"{(o_f_cur[0]+o_u_cur[0]):,.0f} MW avg", f"{(o_f_prv[0]+o_u_prv[0]):,.0f} MW", f"{of_diff:+,.0f} MW" if of_pct is not None else "n/a", *_impact_tag(None, of_diff, 1000, 450)),
        ("Twin Cities Temp (KMSP)", f"{t_cur[0]:.0f}&deg;F avg ({t_cur[1]:.0f}&ndash;{t_cur[2]:.0f}&deg;F)", f"{t_prv[0]:.0f}&deg;F", f"{t_diff:+.0f}&deg;F", *_impact_tag(None, t_diff, 12, 6)),
        ("Energy (MEC) vs. Cong. (MCC)", f"MEC {_fmt_signed(sum_mec)} / MCC {_fmt_signed(sum_mcc)}", "Day sum", "Spread split", "Key Driver", "t-hi" if abs(sum_spread) > 50 else "t-low"),
    ]
    drv_html = "".join(
        f"<tr><td><b>{name}</b></td><td class='mono'>{cur}</td><td class='mono' style='color:#8590a6;'>{prv}</td>"
        f"<td class='mono'>{chg}</td><td><span class='tag {cls}'>{lbl}</span></td></tr>"
        for name, cur, prv, chg, lbl, cls in driver_rows
    )

    # Hourly Plotly chart: DA vs RT lines + spread bar
    fig = go.Figure()
    bar_colors = ["rgba(52,211,153,0.45)" if v >= 0 else "rgba(248,113,113,0.45)" for v in g["spread"]]
    fig.add_trace(go.Bar(x=g["hr_lbl"], y=g["spread"], name="Spread (DA−RT)", marker_color=bar_colors, yaxis="y2", hovertemplate="Spread: $%{y:+.2f}/MWh<extra></extra>"))
    fig.add_trace(go.Scatter(x=g["hr_lbl"], y=g["da"], name="Day-Ahead LMP", line=dict(color="#60a5fa", width=2.2), hovertemplate="DA: $%{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=g["hr_lbl"], y=g["rt"], name="Real-Time LMP", line=dict(color="#f59e0b", width=2.2), hovertemplate="RT: $%{y:.2f}<extra></extra>"))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#0d1118",
        height=300, autosize=True, margin=dict(l=54, r=54, t=16, b=46),
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=10)),
        xaxis=dict(gridcolor="#1e2430"),
        yaxis=dict(gridcolor="#1e2430", title="Price ($/MWh)"),
        yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Spread ($/MWh)"),
        hovermode="x unified",
    )
    chart_html = pio.to_html(fig, include_plotlyjs="cdn", full_html=False, config={"responsive": True, "displayModeBar": False})

    # Key hours: 3 worst RT spikes + 3 best DA premiums
    def _act_str(mw: float) -> str:
        if mw > 0:
            return f"INC {mw:.2f}"
        if mw < 0:
            return f"DEC {abs(mw):.2f}"
        return "SKIP"

    worst3 = g.sort_values("spread").head(3)
    best3 = g.sort_values("spread", ascending=False).head(3)
    key_rows = ""
    for grp_lbl, sub in [("Worst RT Spike", worst3), ("Biggest DA Cushion", best3)]:
        for r in sub.itertuples(index=False):
            cls = "neg" if r.spread < 0 else "pos"
            e_res = r.ens_mw * r.spread - abs(r.ens_mw) * fee
            key_rows += (
                f"<tr><td>{grp_lbl}</td><td class='mono'>{r.hr_lbl}</td>"
                f"<td class='mono'>${r.da:.2f}</td><td class='mono'>${r.rt:.2f}</td>"
                f"<td class='mono {cls}'>{_fmt_signed(r.spread)}</td>"
                f"<td class='mono'>{_act_str(r.ens_mw)}</td>"
                f"<td class='mono {'pos' if e_res > 0 else ('neg' if e_res < 0 else '')}'>{_fmt_signed(e_res)}</td></tr>"
            )

    # Full 24h collapsible table
    all_rows = ""
    for r in g.itertuples(index=False):
        e_res = r.ens_mw * r.spread - abs(r.ens_mw) * fee
        all_rows += (
            f"<tr><td class='mono'>{r.hr_lbl}</td><td class='mono'>${r.da:.2f}</td><td class='mono'>${r.rt:.2f}</td>"
            f"<td class='mono {'pos' if r.spread >= 0 else 'neg'}'>{_fmt_signed(r.spread)}</td>"
            f"<td class='mono'>{_fmt_signed(r.d_mec)}</td><td class='mono'>{_fmt_signed(r.d_mcc)}</td>"
            f"<td class='mono'>{_act_str(r.a_mw)}</td><td class='mono'>{_act_str(r.d_mw)}</td>"
            f"<td class='mono'>{_act_str(r.ens_mw)}</td>"
            f"<td class='mono {'pos' if e_res > 0 else ('neg' if e_res < 0 else '')}'>{_fmt_signed(e_res)}</td></tr>"
        )

    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Yesterday's Debrief ({yday}) — MISO MINN.HUB</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: #0c0e14; color: #e5e7eb;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13.5px; line-height: 1.56;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 14px 18px 40px; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
      gap: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 8px; margin-bottom: 10px;
    }}
    h1 {{ font-size: 1.14rem; margin: 0; font-weight: 700; color: #f3f4f6; }}
    h2 {{ font-size: 0.92rem; margin: 0 0 8px; font-weight: 600; color: #f3f4f6; }}
    p {{ margin: 0 0 8px; color: #cbd5e1; }}
    p:last-child {{ margin-bottom: 0; }}
    .meta {{ color: #788296; font-size: 0.75rem; }}
    .nav-strip {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
      padding: 6px 12px; margin-bottom: 12px; background: #111520;
      border: 1px solid #1e2430; border-radius: 4px; font-size: 0.74rem;
    }}
    .nav-strip a {{ color: #9ca3af; text-decoration: none; padding: 2px 7px; border-radius: 3px; font-weight: 500; white-space: nowrap; }}
    .nav-strip a:hover {{ color: #f3f4f6; background: #1a2130; }}
    .nav-strip a.active {{ color: #fbbf24; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); font-weight: 600; }}
    .story {{
      background: linear-gradient(135deg, #131926 0%, #10141f 100%);
      border: 1px solid #243044; border-left: 3px solid #f59e0b;
      border-radius: 5px; padding: 16px 18px; margin-bottom: 12px;
    }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 3px; margin-bottom: 7px;
      font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; font-weight: 700; letter-spacing: 0.05em;
    }}
    .b-green {{ color: #34d399; background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.3); }}
    .b-red {{ color: #f87171; background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.3); }}
    .b-amber {{ color: #fbbf24; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }}
    @media (max-width: 780px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
    .kpi {{ background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 11px 13px; }}
    .kpi .lbl {{ font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.05em; color: #788296; }}
    .kpi .val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 600; color: #f3f4f6; margin-top: 2px; }}
    .kpi .sub {{ font-size: 0.7rem; color: #8590a6; margin-top: 2px; }}
    .pos {{ color: #34d399 !important; }}
    .neg {{ color: #f87171 !important; }}
    .card {{ background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 14px 16px; margin-bottom: 12px; }}
    .scroll-x {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; }}
    th, td {{ text-align: left; padding: 6px 9px; border-bottom: 1px solid #1a202e; white-space: nowrap; }}
    th {{ color: #788296; font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .tag {{ display: inline-block; padding: 1px 6px; border-radius: 3px; font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; font-weight: 600; }}
    .t-hi {{ color: #fbbf24; background: rgba(245,158,11,0.12); }}
    .t-mid {{ color: #93c5fd; background: rgba(59,130,246,0.12); }}
    .t-low {{ color: #9ca3af; background: rgba(156,163,175,0.12); }}
    details summary {{ cursor: pointer; font-weight: 600; font-size: 0.85rem; color: #f3f4f6; }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Yesterday's Morning Debrief — {yday}</h1>
        <div class="meta">Plain-English recap of yesterday's settlement, what moved the grid vs. {prev_day}, and how each model reacted · <code>MINN.HUB</code></div>
      </div>
      <div class="meta mono">UPD {updated_utc}</div>
    </header>

    <div class="nav-strip mono">
      <a href="./overview.html">Overview</a>
      <a href="./index.html">Live Cockpit</a>
      <a class="active" href="./yesterday.html">Yesterday's Debrief</a>
      <a href="./client.html">Client Desk</a>
      <a href="./champion.html">Champion (97)</a>
      <a href="./research.html">Research Lab</a>
      <a href="./models.html">Model Guide &amp; Math</a>
      <a href="./learn.html">Study Guide</a>
    </div>

    <section class="story">
      <span class="badge {mood_cls}">{mood} · {yday}</span>
      <p>{lead}</p>
      <p>{drv_scope}</p>
      <p>{phys_sent}</p>
      <p>{model_sent}</p>
      <p style="margin-top:8px; font-size:0.79rem; color:#93c5fd;">
        <b>Local vs. Midwest-Wide:</b> {reg_line} &nbsp;—&nbsp; <span style="color:#9ca3af;">{reg_note}</span>
      </p>
    </section>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Model A (Base)</div>
        <div class="val {'pos' if a_pnl >= 0 else 'neg'}">{_fmt_signed(a_pnl)}</div>
        <div class="sub">{a_hrs} active hrs · {a_wr:.0f}% win · 1.0 MW</div>
      </div>
      <div class="kpi">
        <div class="lbl">Model D (Solar+Outages)</div>
        <div class="val {'pos' if d_pnl >= 0 else 'neg'}">{_fmt_signed(d_pnl)}</div>
        <div class="sub">{d_hrs} active hrs · {d_wr:.0f}% win · 1.0 MW</div>
      </div>
      <div class="kpi">
        <div class="lbl">Ensemble (AD · Vol-Sized)</div>
        <div class="val {'pos' if e_pnl >= 0 else 'neg'}">{_fmt_signed(e_pnl)}</div>
        <div class="sub">{e_hrs} active hrs · {e_wr:.0f}% win · {vol_mult:.2f} MW</div>
      </div>
      <div class="kpi">
        <div class="lbl">Always INC (24h Blind)</div>
        <div class="val {'pos' if inc_pnl >= 0 else 'neg'}">{_fmt_signed(inc_pnl)}</div>
        <div class="sub">Fee: ${fee:.2f}/MWh · {inc_hrs_pos}/24 green hrs</div>
      </div>
    </div>

    <div class="card">
      <h2>What Moved the Market ({yday} vs. {prev_day})</h2>
      <div class="scroll-x">
        <table>
          <thead><tr><th>Factor</th><th>{yday}</th><th>{prev_day}</th><th>Change</th><th>Impact</th></tr></thead>
          <tbody>{drv_html}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Hourly Day-Ahead vs. Real-Time Prices ({yday})</h2>
      {chart_html}
      <div class="meta" style="margin-top:6px;">
        Green bars = Day-Ahead cleared higher than Real-Time (<code>INC</code> wins). Red bars = Real-Time ran hotter than Day-Ahead (<code>INC</code> loses).
      </div>
    </div>

    <div class="card">
      <h2>Biggest Hours of the Day</h2>
      <div class="scroll-x">
        <table>
          <thead><tr><th>Moment</th><th>Hour (CT)</th><th>DA</th><th>RT</th><th>Spread</th><th>Ensemble Call</th><th>Ensemble P&amp;L</th></tr></thead>
          <tbody>{key_rows}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <details>
        <summary>Full 24-Hour Settlement Table ({yday})</summary>
        <div class="scroll-x" style="margin-top:10px;">
          <table>
            <thead><tr><th>Hour (CT)</th><th>DA</th><th>RT</th><th>Spread</th><th>Δ Energy</th><th>Δ Cong.</th><th>Model A</th><th>Model D</th><th>Ensemble</th><th>Ens. P&amp;L</th></tr></thead>
            <tbody>{all_rows}</tbody>
          </table>
        </div>
      </details>
    </div>

    <footer>Yesterday's Debrief · Auto-generated every morning from settled MISO &amp; weather data · <a href="./index.html" style="color:#60a5fa; text-decoration:none;">← Back to Live Cockpit</a></footer>
  </div>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "yesterday.html"
    out.write_text(html)
    logger.info("Built Yesterday's Debrief (%s) -> %s", yday, out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_yesterday_page()
