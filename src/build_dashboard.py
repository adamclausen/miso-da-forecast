"""Build a self-contained interactive Plotly dashboard (`docs/index.html`).

Layout (top-to-bottom, Safari-safe full-width cards):
  1. Header + Drift Banner + KPI Strip
  2. Live Model Race (Model A vs. Challenger summary)
  3. Paper-Trade Profit & Loss (2 clean rows per day: Model A & Challenger,
     expandable per-bid plain-English rationale)
  4. Latest 24-Hour DA LMP Forecast Curve
  5. Regional Wind Forecast (MISO North MW + 4-station 100m wind speed)
  6. Henry Hub Natural Gas Spot Price (trailing 180 days, $/MMBtu)
  7. $100K Backtest Equity Curve (540 OOF days, $0.50/MWh fee)
  8. Predicted LMP Components (MEC/MCC/MLC) + Seasonal DA MAE
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

REPORTS_DIR = Path("reports")
DOCS_DIR = Path("docs")
STARTING_CAPITAL = 100_000.0
FEE_PER_MWH = 0.50

logger = logging.getLogger(__name__)


def _latest_forecast_csv(reports_dir: Path) -> Path | None:
    files = sorted((reports_dir / "daily_forecasts").glob("forecast_*.csv"))
    return files[-1] if files else None


def _fig_html(fig: go.Figure, include_plotlyjs: str | bool = False) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config={"responsive": True, "displayModeBar": False},
    )


def _desk_layout(fig: go.Figure, height: int = 330, b: int = 70, l: int = 58, r: int = 20, yaxis_title: str = "", xaxis_title: str = "") -> None:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=11, color="#94a3b8"),
        height=height,
        margin=dict(l=l, r=r, t=14, b=b),
        xaxis=dict(title=xaxis_title, gridcolor="rgba(255,255,255,0.04)", zerolinecolor="rgba(255,255,255,0.08)", linecolor="#232a36"),
        yaxis=dict(title=yaxis_title, gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.10)", linecolor="#232a36"),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10, color="#94a3b8")),
        hoverlabel=dict(bgcolor="#1e2430", bordercolor="#334155", font=dict(family="JetBrains Mono, monospace", size=11, color="#e2e8f0")),
    )


def _compute_equity_series(oof: pd.DataFrame, mw: np.ndarray, fee_arr: np.ndarray | float = FEE_PER_MWH) -> pd.Series:
    net = mw * oof["da_rt_spread"].to_numpy(dtype=float) - np.abs(mw) * fee_arr
    daily = pd.DataFrame({"operating_date": oof["operating_date"], "net": net}).groupby("operating_date", sort=True)["net"].sum()
    return STARTING_CAPITAL + daily.cumsum()


def _dynamic_fee_arr(oof: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (l2std, dynamic_fee_mwh) strictly from D-2 realized DA-RT spread std."""
    dd = oof.groupby("operating_date")["da_rt_spread"].std().reset_index().sort_values("operating_date")
    dd["l2std"] = dd["da_rt_spread"].shift(2).fillna(dd["da_rt_spread"].median())
    merged = oof[["operating_date"]].merge(dd[["operating_date", "l2std"]], on="operating_date", how="left")
    l2std = merged["l2std"].to_numpy(dtype=float)
    fees = np.clip(0.50 + 0.04 * np.maximum(0.0, l2std - 15.0), 0.50, 5.00)
    return l2std, fees


def _bid_reason(
    side: str,
    spread_p50: float,
    spike_prob: float,
    wf_north: float | None,
    load_lrz1: float | None,
    gas_price: float | None,
    ws100: float | None,
    include_extras: bool = False,
) -> str:
    ctx_parts: list[str] = []
    if include_extras and wf_north is not None and pd.notna(wf_north):
        ctx_parts.append(f"North wind {wf_north/1000.0:.1f} GW")
    if ws100 is not None and pd.notna(ws100):
        ctx_parts.append(f"100m speed {ws100:.1f} m/s")
    if load_lrz1 is not None and pd.notna(load_lrz1):
        ctx_parts.append(f"LRZ1 load {load_lrz1/1000.0:.1f} GW")
    if include_extras and gas_price is not None and pd.notna(gas_price):
        ctx_parts.append(f"Henry Hub ${gas_price:.2f}")
    ctx = ", ".join(ctx_parts)

    if side == "INC":
        core = f"Pred spread +${spread_p50:.2f} (> $2.00) & spike risk {spike_prob*100:.1f}% (< 15%)"
    elif side == "DEC":
        core = f"Pred spread ${spread_p50:.2f} (< -$5.00, RT > DA) & spike risk {spike_prob*100:.1f}% (< 15%)"
    else:
        why = []
        if -5.0 <= spread_p50 <= 2.0:
            why.append(f"spread ${spread_p50:.2f} inside [-$5, +$2]")
        if spike_prob >= 0.15:
            why.append(f"spike risk {spike_prob*100:.1f}% ≥ 15%")
        core = "SKIP: " + " & ".join(why)
    return f"{core}. {ctx}." if ctx else core


def _format_ct_window(ct_raw: str, he: int) -> str:
    """Format e.g. '2026-12-24 16:00 CST' into '4:00–5:00 PM CT'."""
    try:
        tz_lbl = "CDT" if "CDT" in ct_raw else "CST"
        hh_mm = ct_raw.replace(" CST", "").replace(" CDT", "")[-5:]
        h = int(hh_mm.split(":")[0])
        h_end = (h + 1) % 24
        def _fmt(hr: int) -> str:
            ampm = "AM" if hr < 12 else "PM"
            hr12 = 12 if hr % 12 == 0 else hr % 12
            return f"{hr12}:00 {ampm}"
        return f"<b>{_fmt(h).replace(' AM','').replace(' PM','')}–{_fmt(h_end)} {tz_lbl}</b><br><span style='color:#64748b; font-size:0.75rem;'>HE {he} EST</span>"
    except Exception:
        return f"HE {he} EST"


def _outcome_reason(side: str, pred_spread: float, ada: float, art: float, net_pnl: float) -> str:
    act_sp = ada - art
    if side == "INC":
        if net_pnl >= 0:
            return f"Won: RT cleared ${act_sp:.2f} below DA (est. +${pred_spread:.2f}, fee $0.50)."
        return f"Lost: RT cleared ${abs(act_sp):.2f} above DA (est. +${pred_spread:.2f}, fee $0.50)."
    if net_pnl >= 0:
        return f"Won: RT surged ${-act_sp:.2f} above DA (est. ${pred_spread:.2f}, fee $0.50)."
    return f"Lost: RT fell ${act_sp:.2f} below DA (est. ${pred_spread:.2f}, fee $0.50)."


def _build_yesterday_modal(reports_dir: Path) -> tuple[str, str, str]:
    """Return (tile_inner_html, modal_html, date_label) for the most recent settled day."""
    chal_log_path = reports_dir / "challenger_log.parquet"
    da_path = Path("data/raw/miso/da_hourly_lmp.parquet")
    rt_path = Path("data/raw/miso/rt_hourly_lmp.parquet")

    empty_tile = (
        "<div class='label'>Yesterday's Results</div>"
        "<div class='value' style='font-size:1.05rem;'>Pending</div>"
        "<div class='sub'>First settled day arrives after tomorrow · <span class='btn-link'>Details ▸</span></div>"
    )
    empty_modal = (
        "<div class='modal-title'>Yesterday's Results</div>"
        "<div class='meta' style='margin-top:8px;'>No fully settled DA+RT operating day yet. "
        "Once MISO publishes Real-Time prices for the first logged day (starting with <b>2026-12-24</b>), "
        "this view will show every Model A and Challenger bid, its realized P&amp;L, and why it won or lost.</div>"
    )

    if not (chal_log_path.exists() and da_path.exists() and rt_path.exists()):
        return empty_tile, empty_modal, "Pending"

    clog = pd.read_parquet(chal_log_path)
    if clog.empty:
        return empty_tile, empty_modal, "Pending"
    clog["interval_start_utc"] = pd.to_datetime(clog["interval_start_utc"], utc=True)

    da = pd.read_parquet(da_path)
    da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
    rt = pd.read_parquet(rt_path)
    rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
    m = clog.merge(da[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
    m = m.merge(rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")

    settled_dates = [
        d for d in sorted(m["operating_date"].unique(), reverse=True)
        if m.loc[m["operating_date"] == d, ["actual_da", "actual_rt"]].notna().all().all()
    ]
    if not settled_dates:
        return empty_tile, empty_modal, "Pending"

    yd = str(settled_dates[0])
    grp = m[m["operating_date"] == yd].sort_values("est_he")

    summaries: dict[str, tuple[float, float, str]] = {}
    tab_btns: list[str] = []
    tab_panels: list[str] = []
    first_tab = True
    for key, label, short_lbl, mw_c, sp_c, pill_cls in [
        ("a", "Model A (Base)", "Model A", "a_mw", "a_spread_p50", "pill-a"),
        ("d", "Model D (Solar+Outages)", "Model D", "d_mw", "d_spread_p50", "pill-d"),
        ("c", "Ensemble (AD)", "Ensemble", "ens_mw", "ens_spread_p50", "pill-c"),
    ]:
        if mw_c not in grp.columns:
            continue
        mw_arr = grp[mw_c].to_numpy(dtype=float)
        sp_pred_arr = grp[sp_c].to_numpy(dtype=float)
        sp_act = (grp["actual_da"] - grp["actual_rt"]).to_numpy(dtype=float)
        net_arr = mw_arr * sp_act - np.abs(mw_arr) * FEE_PER_MWH
        est_arr = mw_arr * sp_pred_arr - np.abs(mw_arr) * FEE_PER_MWH
        active_mask = mw_arr != 0
        tot = float(net_arr.sum())
        est_tot = float(est_arr.sum())
        notional = float(np.sum(np.abs(mw_arr) * grp["actual_da"].to_numpy(dtype=float)))
        roi = (tot / notional * 100.0) if notional > 0 else 0.0
        col = "#10b981" if tot >= 0 else "#ef4444"
        summaries[key] = (tot, roi, col)

        n_traded = int(active_mask.sum())
        n_wins = int((net_arr[active_mask] > 0).sum()) if n_traded else 0
        win_pct = (n_wins / n_traded * 100.0) if n_traded else 0.0
        best_hr = float(net_arr[active_mask].max()) if n_traded else 0.0
        worst_hr = float(net_arr[active_mask].min()) if n_traded else 0.0

        trs: list[str] = []
        note_trs: list[str] = []
        for _, hr in grp.iterrows():
            mw_v = float(hr[mw_c])
            if mw_v == 0:
                continue
            side = "INC" if mw_v > 0 else "DEC"
            pos_tag = (
                "<span class='tag-buy'>INC</span>"
                if side == "INC"
                else "<span style='color:#60a5fa; font-family:JetBrains Mono,monospace; font-weight:600; font-size:0.76rem;'>DEC</span>"
            )
            ada, art = float(hr["actual_da"]), float(hr["actual_rt"])
            psp = float(hr[sp_c])
            asp = ada - art
            pnl_v = mw_v * asp - abs(mw_v) * FEE_PER_MWH
            pcls = "pos" if pnl_v >= 0 else "neg"
            scls = "pos" if asp >= 0 else "neg"
            why = _outcome_reason(side, psp, ada, art, pnl_v)
            tw = _format_ct_window(str(hr.get("interval_start_ct", "")), int(hr["est_he"]))
            trs.append(
                f"<tr>"
                f"<td style='white-space:nowrap;'>{tw}</td>"
                f"<td style='white-space:nowrap;'>{pos_tag}</td>"
                f"<td class='mono' style='text-align:right; white-space:nowrap;'>${ada:.2f}</td>"
                f"<td class='mono' style='text-align:right; white-space:nowrap;'>${art:.2f}</td>"
                f"<td class='{scls}' style='text-align:right; white-space:nowrap; font-weight:500;'>${asp:+.2f}</td>"
                f"<td class='mono' style='text-align:right; white-space:nowrap; color:#9ca3af;'>${psp:+.2f}</td>"
                f"<td class='{pcls}' style='text-align:right; white-space:nowrap;'>${pnl_v:+,.2f}</td>"
                f"</tr>"
            )
            note_trs.append(
                f"<tr><td style='white-space:nowrap;'>{tw}</td><td class='{pcls}' style='white-space:nowrap;'>${pnl_v:+,.2f}</td><td style='color:#cbd5e1;'>{why}</td></tr>"
            )

        active_cls = " active" if first_tab else ""
        first_tab = False
        tab_btns.append(
            f"<button class='tab-btn{active_cls}' onclick=\"switchTab('yd-tab-{key}', this)\">"
            f"<span class='{pill_cls}'>{short_lbl}</span> · <span style='color:{col};'>${tot:+,.2f}</span>"
            f"</button>"
        )
        strip_html = (
            f"<div class='yd-strip'>"
            f"<div><span class='yd-lbl'>Net P&amp;L</span><span class='mono' style='color:{col}; font-weight:600;'>${tot:+,.2f}</span></div>"
            f"<div><span class='yd-lbl'>ROI (Notional)</span><span class='mono'>{roi:+.1f}%</span></div>"
            f"<div><span class='yd-lbl'>Win Rate</span><span class='mono'>{n_wins}/{n_traded} ({win_pct:.0f}%)</span></div>"
            f"<div><span class='yd-lbl'>Est. vs Actual</span><span class='mono'>${est_tot:+,.2f} / ${tot:+,.2f}</span></div>"
            f"<div><span class='yd-lbl'>Best / Worst</span><span class='mono'><span style='color:#10b981;'>${best_hr:+,.2f}</span> / <span style='color:{'#10b981' if worst_hr>=0 else '#ef4444'};'>${worst_hr:+,.2f}</span></span></div>"
            f"</div>"
        )
        tab_panels.append(
            f"<div class='tab-panel{active_cls}' id='yd-tab-{key}'>"
            f"{strip_html}"
            f"<div class='scroll-x'>"
            f"<table><thead><tr>"
            f"<th>Window</th><th>Side</th>"
            f"<th style='text-align:right;'>DA</th><th style='text-align:right;'>RT</th>"
            f"<th style='text-align:right;'>Actual Sprd</th><th style='text-align:right;'>Est. Sprd</th>"
            f"<th style='text-align:right; white-space:nowrap;'>Net P&amp;L</th>"
            f"</tr></thead>"
            f"<tbody>{''.join(trs) or '<tr><td colspan=\"7\">No bids placed.</td></tr>'}</tbody></table>"
            f"</div>"
            f"<details class='drawer' style='margin-top:10px;'>"
            f"<summary>▸ Show formula &amp; plain-English hour notes</summary>"
            f"<div class='meta' style='margin-bottom:6px;'><b>INC</b> = (DA − RT) − $0.50 fee · <b>DEC</b> = (RT − DA) − $0.50 fee · Spread shown as <code>DA − RT</code>.</div>"
            f"<div class='scroll-x'><table><thead><tr><th>Window</th><th>Net P&amp;L</th><th>Summary</th></tr></thead>"
            f"<tbody>{''.join(note_trs) or '<tr><td colspan=\"3\">No bids placed.</td></tr>'}</tbody></table></div>"
            f"</details>"
            f"</div>"
        )

    a_tot, a_roi, a_col = summaries["a"]
    d_tot, d_roi, d_col = summaries.get("d", (0.0, 0.0, "#9ca3af"))
    c_tot, c_roi, c_col = summaries["c"]
    tile_html = (
        f"<div class='label'>Yesterday ({yd})</div>"
        f"<div class='mono' style='margin-top:4px; font-size:0.8rem; line-height:1.45;'>"
        f"<div><span class='pill-a'>A:</span> <b style='color:{a_col};'>${a_tot:+,.2f}</b> <span class='muted'>({a_roi:+.1f}%)</span></div>"
        f"<div><span class='pill-d'>D:</span> <b style='color:{d_col};'>${d_tot:+,.2f}</b> <span class='muted'>({d_roi:+.1f}%)</span></div>"
        f"<div><span class='pill-c'>E:</span> <b style='color:{c_col};'>${c_tot:+,.2f}</b> <span class='muted'>({c_roi:+.1f}%)</span></div>"
        f"</div>"
        f"<div class='sub'><span class='btn-link'>Inspect results ▸</span></div>"
    )
    modal_html = (
        f"<div class='modal-title'>Settled Results — {yd} (MISO MINN.HUB)</div>"
        f"<div class='meta' style='margin-top:2px; margin-bottom:10px;'>Realized profit/loss per hourly bid · 1 MW flat · $0.50/MWh fee included · switch tabs to compare models</div>"
        f"<div class='tabs'>{''.join(tab_btns)}</div>"
        + "".join(tab_panels)
    )
    return tile_html, modal_html, yd


def _build_ledger_rows(reports_dir: Path) -> tuple[str, str, str]:
    """Return (latest_pending_html, yesterday_settled_html, history_compact_html)."""
    chal_log_path = reports_dir / "challenger_log.parquet"
    da_path = Path("data/raw/miso/da_hourly_lmp.parquet")
    rt_path = Path("data/raw/miso/rt_hourly_lmp.parquet")
    empty = "<tr><td colspan='7'>No live days logged yet.</td></tr>"
    if not chal_log_path.exists():
        return empty, empty, empty

    clog = pd.read_parquet(chal_log_path)
    if clog.empty:
        return empty, empty, empty

    clog["interval_start_utc"] = pd.to_datetime(clog["interval_start_utc"], utc=True)
    if da_path.exists():
        da = pd.read_parquet(da_path)
        da["interval_start_utc"] = pd.to_datetime(da["Interval Start"], utc=True)
        clog = clog.merge(da[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
    else:
        clog["actual_da"] = np.nan

    if rt_path.exists():
        rt = pd.read_parquet(rt_path)
        rt["interval_start_utc"] = pd.to_datetime(rt["Interval Start"], utc=True)
        clog = clog.merge(rt[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
    else:
        clog["actual_rt"] = np.nan

    model_specs = [
        ("Model A (Base)", "a_mw", "a_spread_p50", "a_spike_prob", "pill-a"),
        ("Model D (Solar+Outages)", "d_mw", "d_spread_p50", "d_spike_prob", "pill-d"),
        ("Ensemble (AD)", "ens_mw", "ens_spread_p50", "ens_spike_prob", "pill-c"),
    ]

    all_dates = sorted(clog["operating_date"].unique(), reverse=True)
    pending_dates: list[str] = []
    settled_dates: list[str] = []
    for d in all_dates:
        g = clog[clog["operating_date"] == d]
        if g["actual_da"].notna().all() and g["actual_rt"].notna().all():
            settled_dates.append(str(d))
        else:
            pending_dates.append(str(d))

    idx_counter = [0]

    today_ct = pd.Timestamp.now(tz="America/Chicago").strftime("%Y-%m-%d")

    def _status_badge(op_d: str, settled: bool) -> str:
        if settled:
            return "<span class='st-badge st-settled'>Settled</span>"
        if op_d == today_ct:
            return "<span class='st-badge st-live'>In Delivery</span>"
        if op_d > today_ct:
            return "<span class='st-badge st-pre'>Pre-Market</span>"
        return "<span class='st-badge st-wait'>Awaiting RT</span>"

    def _rows_for_dates(target_dates: list[str]) -> str:
        parts: list[str] = []
        for op_d in target_dates:
            grp = clog[clog["operating_date"] == op_d].sort_values("est_he")
            settled = grp["actual_da"].notna().all() and grp["actual_rt"].notna().all()
            badge = _status_badge(str(op_d), settled)
            for m_label, mw_c, sp_c, risk_c, pill_cls in model_specs:
                if mw_c not in grp.columns:
                    continue
                idx = idx_counter[0]
                idx_counter[0] += 1
                mw_arr = grp[mw_c].to_numpy(dtype=float)
                sp_arr = grp[sp_c].to_numpy(dtype=float)
                active_hrs = int((mw_arr != 0).sum())
                exp_net = float(np.sum(mw_arr * sp_arr - np.abs(mw_arr) * FEE_PER_MWH))
                if settled:
                    act_spread = (grp["actual_da"] - grp["actual_rt"]).to_numpy(dtype=float)
                    act_net = float(np.sum(mw_arr * act_spread - np.abs(mw_arr) * FEE_PER_MWH))
                    act_cls = "pos" if act_net >= 0 else "neg"
                    act_str = f"${act_net:+,.2f}"
                else:
                    act_cls = ""
                    act_str = "Pending"

                detail_trs: list[str] = []
                for _, hr in grp.iterrows():
                    mw_v = float(hr[mw_c])
                    if mw_v == 0:
                        continue
                    side = "INC" if mw_v > 0 else "DEC"
                    pos_lbl = "<span class='tag-buy'>Sell DA (INC)</span>" if side == "INC" else "<span style='color:#60a5fa; font-family:JetBrains Mono,monospace; font-weight:600;'>Buy DA (DEC)</span>"
                    time_html = _format_ct_window(str(hr.get("interval_start_ct", "")), int(hr["est_he"]))
                    sp50 = float(hr[sp_c])
                    rk = float(hr[risk_c])
                    reason = _bid_reason(
                        side, sp50, rk,
                        hr.get("wf_north_mw"), hr.get("lf_lrz1_mtlf"),
                        hr.get("hh_gas_price"), hr.get("wind_speed100"),
                        include_extras=(mw_c in ("ens_mw", "d_mw")),
                    )
                    if mw_c == "ens_mw" and pd.notna(hr.get("ens_l2std")):
                        reason += f" Vol-sized {abs(mw_v):.2f} MW (D-2 std ${float(hr['ens_l2std']):.2f})."
                    ada, art = hr["actual_da"], hr["actual_rt"]
                    if pd.notna(ada) and pd.notna(art):
                        da_s, rt_s = f"${float(ada):.2f}", f"${float(art):.2f}"
                        pnl_v = mw_v * (float(ada) - float(art)) - abs(mw_v) * FEE_PER_MWH
                        pnl_s = f"<span class='{'pos' if pnl_v>=0 else 'neg'}'>${pnl_v:+,.2f}</span>"
                    else:
                        da_s = rt_s = "—"
                        pnl_s = "Pending"
                    mw_s = f"{abs(mw_v):.2f}".rstrip("0").rstrip(".")
                    detail_trs.append(
                        f"<tr><td style='white-space:nowrap;'>{time_html}</td>"
                        f"<td style='white-space:nowrap;'>{pos_lbl}<br><span style='color:#6b7280; font-size:0.74rem;'>{mw_s} MWh @ MINN.HUB</span></td>"
                        f"<td>${sp50:.2f}</td><td>{rk*100:.1f}%</td>"
                        f"<td style='white-space:nowrap;'>{da_s} / {rt_s}</td><td>{pnl_s}</td>"
                        f"<td style='color:#cbd5e1;'>{reason}</td></tr>"
                    )
                detail_table = (
                    "<table style='margin-top:8px;'>"
                    "<thead><tr><th>Delivery Window</th><th>Position</th><th>Est. Spread</th><th>Spike Risk</th><th>DA / RT</th><th>Net P&amp;L</th><th>Why This Bid Was Made</th></tr></thead>"
                    f"<tbody>{''.join(detail_trs) or '<tr><td colspan=\"7\">No bids placed (skipped all 24 hours).</td></tr>'}</tbody></table>"
                )
                parts.append(
                    f"<tr class='ledger-row' onclick='toggleDetail({idx})'>"
                    f"<td class='mono'><b>{op_d}</b></td>"
                    f"<td><span class='pill {pill_cls}'>{m_label}</span></td>"
                    f"<td>{badge}</td>"
                    f"<td class='mono'>{active_hrs} / 24</td>"
                    f"<td class='mono'>${exp_net:,.2f}</td>"
                    f"<td class='{act_cls}'>{act_str}</td>"
                    f"<td><span class='btn-link' id='lbl-{idx}'>View bids ▾</span></td></tr>"
                    f"<tr class='detail-row' id='det-{idx}'><td colspan='7'><div class='detail-box'>"
                    f"<div style='font-size:0.82rem; color:#e5e7eb; margin-bottom:4px;'><b>{m_label} — {op_d} · MISO Minnesota Hub (MINN.HUB)</b></div>"
                    f"<div style='font-size:0.75rem; color:#6b7280; margin-bottom:6px;'><b>INC</b> sells 1 MWh DA (profits if DA &gt; RT); <b>DEC</b> buys 1 MWh DA (profits if RT &gt; DA). Auto-settles at RT · $0.50/MWh fee.</div>"
                    f"{detail_table}</div></td></tr>"
                )
        return "".join(parts)

    latest_html = _rows_for_dates(pending_dates[:2]) or "<tr><td colspan='7' class='muted'>No pending days yet.</td></tr>"
    yesterday_html = _rows_for_dates(settled_dates[:1]) or "<tr><td colspan='7' class='muted'>First settled day arrives after MISO publishes Real-Time prices (starting with 2026-12-23 tomorrow morning).</td></tr>"

    # Compact 1-row-per-day overview for All History
    hist_parts: list[str] = []
    for op_d in all_dates[:30]:
        grp = clog[clog["operating_date"] == op_d]
        settled = grp["actual_da"].notna().all() and grp["actual_rt"].notna().all()
        cells: list[str] = []
        for _, mw_c, sp_c, _, _ in model_specs:
            if mw_c not in grp.columns:
                cells.append("<td>—</td>")
                continue
            mw_a = grp[mw_c].to_numpy(dtype=float)
            sp_a = grp[sp_c].to_numpy(dtype=float)
            hrs = int((mw_a != 0).sum())
            if settled:
                act_n = float(np.sum(mw_a * (grp["actual_da"] - grp["actual_rt"]).to_numpy(dtype=float) - np.abs(mw_a) * FEE_PER_MWH))
                cls = "pos" if act_n >= 0 else "neg"
                cells.append(f"<td class='{cls}'>${act_n:+,.2f} <span class='muted' style='font-weight:400;'>({hrs}h)</span></td>")
            else:
                exp_n = float(np.sum(mw_a * sp_a - np.abs(mw_a) * FEE_PER_MWH))
                cells.append(f"<td class='mono'>est ${exp_n:,.2f} <span class='muted'>({hrs}h)</span></td>")
        hist_parts.append(
            f"<tr><td class='mono'><b>{op_d}</b></td><td>{_status_badge(str(op_d), settled)}</td>{''.join(cells)}</tr>"
        )
    history_html = "".join(hist_parts) or "<tr><td colspan='5'>No history yet.</td></tr>"
    return latest_html, yesterday_html, history_html


def build_dashboard(reports_dir: Path = REPORTS_DIR, docs_dir: Path = DOCS_DIR) -> Path:
    mm = json.loads((reports_dir / "model_metrics.json").read_text())
    sm = json.loads((reports_dir / "spread_metrics.json").read_text())
    oof = pd.read_parquet(reports_dir / "spread_oof.parquet")

    live_path = reports_dir / "live_metrics.json"
    lm = json.loads(live_path.read_text()) if live_path.exists() else {}
    retrain_path = reports_dir / "retrain_history.json"
    rh = json.loads(retrain_path.read_text()) if retrain_path.exists() else []
    lps_path = reports_dir / "live_paper_summary.json"
    lps = json.loads(lps_path.read_text()) if lps_path.exists() else {}
    chal_path = reports_dir / "challenger_summary.json"
    chal = json.loads(chal_path.read_text()) if chal_path.exists() else {}
    news_path = reports_dir / "headlines.json"
    news = json.loads(news_path.read_text()) if news_path.exists() else {"alerts": [], "headlines": []}
    brief_path = reports_dir / "risk_brief.json"
    brief = json.loads(brief_path.read_text()) if brief_path.exists() else {}

    latest_csv = _latest_forecast_csv(reports_dir)
    fc = pd.read_csv(latest_csv) if latest_csv else pd.DataFrame()
    op_day_label = "N/A"
    fc_mean = fc_min = fc_max = 0.0
    inc_count = 0
    if not fc.empty:
        op_day_label = str(fc["operating_date"].iloc[0])
        fc_mean = float(fc["comp_resid_p50"].mean())
        fc_min = float(fc["comp_resid_p50"].min())
        fc_max = float(fc["comp_resid_p50"].max())
        if "bid_side" in fc.columns:
            inc_count = int((fc["bid_side"] == "INC").sum())

    ledger_latest_html, ledger_yd_html, ledger_hist_html = _build_ledger_rows(reports_dir)
    yd_tile_html, yd_modal_html, _ = _build_yesterday_modal(reports_dir)

    # Build compact alerts & headlines HTML
    alert_html = "".join(
        f"<div style='padding:8px 12px; margin-bottom:8px; border-radius:6px; background:rgba(239,68,68,0.18); border:1px solid #ef4444; font-size:0.86rem;'>"
        f"<b>[{a.get('severity','Alert')}] {a.get('event','')}</b> — {a.get('headline','')}</div>"
        for a in news.get("alerts", [])
    )
    alert_html += "".join(
        f"<div style='padding:8px 12px; margin-bottom:8px; border-radius:6px; background:rgba(245,158,11,0.14); border:1px solid #f59e0b; font-size:0.85rem;'>"
        f"<b>[NNG PIPELINE · {n.get('notice_type','Critical')}]</b> "
        f"<a href='{n.get('url','')}' target='_blank' rel='noopener' style='color:#fde68a; text-decoration:none;'>{n.get('subject','')}</a> "
        f"<span style='color:#94a3b8; font-size:0.78rem;'>(posted {n.get('posted','')})</span></div>"
        for n in news.get("nng_notices", [])
    )
    hl_html = "".join(
        f"<li style='margin-bottom:6px; font-size:0.85rem; line-height:1.4;'>"
        f"<span class='pill pill-a' style='margin-right:6px;'>{h.get('category','')}</span>"
        f"<a href='{h.get('url','')}' target='_blank' rel='noopener' style='color:#e2e8f0; text-decoration:none;'>{h.get('title','')}</a>"
        f" <span style='color:#64748b; font-size:0.78rem;'>({h.get('published','')})</span></li>"
        for h in news.get("headlines", [])
    )
    if not hl_html:
        hl_html = "<li style='color:#94a3b8; font-size:0.85rem;'>No recent headlines fetched yet.</li>"

    b_level = str(brief.get("level", "GREEN")).upper()
    b_colors = {"RED": "#ef4444", "AMBER": "#f59e0b", "GREEN": "#10b981"}
    b_col = b_colors.get(b_level, "#10b981")
    brief_html = (
        f"<div class='brief-line' style='border-left: 3px solid {b_col};'>"
        f"<span class='mono' style='color:{b_col}; font-weight:600; margin-right:8px;'>RISK {b_level}</span>"
        f"<span>{brief.get('summary', 'No brief generated yet.')}</span>"
        f" <span class='muted mono' style='font-size:0.73rem;'>[{brief.get('source', '')}]</span></div>"
        if brief else ""
    )

    # Chart 1: Latest 24-hour forecast curve
    fig_fc = go.Figure()
    if not fc.empty:
        x = fc["est_he"]
        fig_fc.add_trace(go.Scatter(x=x, y=fc["comp_resid_p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_fc.add_trace(go.Scatter(x=x, y=fc["comp_resid_p10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(59, 130, 246, 0.22)", name="DA P10–P90"))
        fig_fc.add_trace(go.Scatter(x=x, y=fc["comp_resid_p50"], mode="lines+markers", line=dict(color="#2563eb", width=2.5), name="DA P50 (comp_resid)"))
        fig_fc.add_trace(go.Scatter(x=x, y=fc["da_lmp_lag_24h"], mode="lines", line=dict(color="#94a3b8", width=1.5, dash="dot"), name="Prior Day Actual (D-1)"))
        if "bid_side" in fc.columns:
            for h in fc.loc[fc["bid_side"] == "INC", "est_he"].astype(int):
                fig_fc.add_vrect(x0=h - 0.45, x1=h + 0.45, fillcolor="rgba(16, 185, 129, 0.14)", line_width=0)
    _desk_layout(fig_fc, height=340, b=78, yaxis_title="$/MWh", xaxis_title="Hour Ending (Fixed EST)")

    # Chart 2 (NEW): Regional Wind Forecast (MISO North MW + 100m wind speed)
    fig_wind = make_subplots(specs=[[{"secondary_y": True}]])
    wf_path = Path("data/raw/miso/wind_forecast.parquet")
    if wf_path.exists():
        wf = pd.read_parquet(wf_path)
        latest_fd = sorted(wf["File Date"].unique())[-1]
        w_sub = wf[wf["File Date"] == latest_fd].sort_values("Interval Start")
        w_ct = pd.to_datetime(w_sub["Interval Start"], utc=True).dt.tz_convert("America/Chicago")
        fig_wind.add_trace(
            go.Scatter(x=w_ct, y=w_sub["North"], mode="lines", name="MISO North Wind Fcst (MW)", line=dict(color="#38bdf8", width=2.4)),
            secondary_y=False,
        )
        fig_wind.add_trace(
            go.Scatter(x=w_ct, y=w_sub["MISO"], mode="lines", name="Total MISO Wind Fcst (MW)", line=dict(color="#64748b", width=1.6, dash="dot")),
            secondary_y=False,
        )
    wx_live = Path("data/raw/weather/weather_forecast_latest.parquet")
    if wx_live.exists():
        wx = pd.read_parquet(wx_live)
        wc = wx[wx["station"].isin(["fargo", "sioux_falls", "worthington", "mason_city"])]
        wc_g = wc.groupby("time", as_index=False)["wind_speed_100m"].mean().sort_values("time")
        wc_ct = pd.to_datetime(wc_g["time"], utc=True).dt.tz_convert("America/Chicago")
        fig_wind.add_trace(
            go.Scatter(x=wc_ct, y=wc_g["wind_speed_100m"], mode="lines", name="Corridor 100m Speed (m/s)", line=dict(color="#34d399", width=2.0)),
            secondary_y=True,
        )
    _desk_layout(fig_wind, height=320, b=80, l=58, r=58, xaxis_title="Time (America/Chicago)")
    fig_wind.update_yaxes(title_text="Wind Output (MW)", gridcolor="rgba(255,255,255,0.05)", linecolor="#232a36", secondary_y=False)
    fig_wind.update_yaxes(title_text="Wind Speed (m/s)", showgrid=False, linecolor="#232a36", secondary_y=True)

    # Chart 3 (NEW): Henry Hub Daily Natural Gas Spot Price (trailing 180 days)
    fig_gas = go.Figure()
    gas_path = Path("data/raw/gas/henry_hub.parquet")
    latest_gas_str = "N/A"
    if gas_path.exists():
        gas = pd.read_parquet(gas_path)
        gas["gas_date"] = pd.to_datetime(gas["gas_date"])
        gas = gas.sort_values("gas_date").tail(180)
        if not gas.empty:
            latest_gas_str = f"${float(gas['hh_price'].iloc[-1]):.2f}/MMBtu"
        fig_gas.add_trace(
            go.Scatter(x=gas["gas_date"], y=gas["hh_price"], mode="lines+markers", marker=dict(size=3), line=dict(color="#f59e0b", width=2.2), name="Henry Hub Spot ($/MMBtu)")
        )
    _desk_layout(fig_gas, height=280, b=48, yaxis_title="$/MMBtu", xaxis_title="Date")

    # Chart 4: $100K Backtest Equity Curve (3 live models vs Always INC, Dynamic Vol-Fee $0.50–$5.00/MWh)
    def _active_mw(df_oof: pd.DataFrame) -> np.ndarray:
        p = df_oof["spread_p50"].to_numpy(dtype=float)
        s = df_oof["spike_prob"].to_numpy(dtype=float)
        return np.where((p > 2.0) & (s < 0.15), 1.0, np.where((p < -5.0) & (s < 0.15), -1.0, 0.0))

    l2std_a, dyn_fee_a = _dynamic_fee_arr(oof)
    eq_always = _compute_equity_series(oof, np.ones(len(oof)), dyn_fee_a)
    eq_a = _compute_equity_series(oof, _active_mw(oof), dyn_fee_a)
    oof_d_path = reports_dir / "spread_oof_d.parquet"
    oof_ens_path = reports_dir / "spread_oof_ens.parquet"

    fig_eq = go.Figure()
    traces: list[tuple[pd.Series, str, str, float]] = [
        (eq_a, f"Model A (Base) [${eq_a.iloc[-1]:,.0f}]", "#3b82f6", 2.2),
    ]
    if oof_d_path.exists():
        oof_d = pd.read_parquet(oof_d_path)
        _, dyn_fee_d = _dynamic_fee_arr(oof_d)
        eq_d = _compute_equity_series(oof_d, _active_mw(oof_d), dyn_fee_d)
        traces.insert(0, (eq_d, f"Model D (Solar+Outages) [${eq_d.iloc[-1]:,.0f}]", "#10b981", 2.5))
    if oof_ens_path.exists():
        oof_ens = pd.read_parquet(oof_ens_path)
        l2std_e, dyn_fee_e = _dynamic_fee_arr(oof_ens)
        vol_mult_oof = np.clip(l2std_e / 20.0, 0.5, 1.5)
        eq_ens = _compute_equity_series(oof_ens, _active_mw(oof_ens) * vol_mult_oof, dyn_fee_e)
        traces.append((eq_ens, f"Ensemble (AD · Vol-Sized) [${eq_ens.iloc[-1]:,.0f}]", "#f59e0b", 2.2))
    traces.append((eq_always, f"Always INC Benchmark [${eq_always.iloc[-1]:,.0f}]", "#94a3b8", 1.4))

    for eq, lbl, color, lw in traces:
        fig_eq.add_trace(go.Scatter(x=pd.to_datetime(eq.index), y=eq.values, mode="lines", name=lbl, line=dict(color=color, width=lw)))
    fig_eq.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="#475569")
    _desk_layout(fig_eq, height=345, b=88, l=68, yaxis_title="Account Equity ($)", xaxis_title="Operating Date")

    # Chart 4b: Apples-to-Apples 2-Line Comparison — MINN.HUB Only vs 3-Hub Equal (MINN + IL + IN, both Ensemble AD · Vol-Sized, DynFee)
    p4_apples_path = reports_dir / "portfolio_4hub_apples_daily.parquet"
    p4_path = p4_apples_path if p4_apples_path.exists() else (reports_dir / "portfolio_4hub_daily.parquet")
    p4_log_path = reports_dir / "portfolio_4hub_log.parquet"
    p4_card_html = ""
    if p4_path.exists():
        p4 = pd.read_parquet(p4_path).sort_values("operating_date")
        dt4 = pd.to_datetime(p4["operating_date"])
        fig_p4 = go.Figure()
        eq3_series = p4[["MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB"]].mean(axis=1) if all(h in p4.columns for h in ("MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB")) else p4.get("PORTFOLIO_4HUB_EQ")
        if "MINN.HUB" in p4.columns:
            eq_mn = STARTING_CAPITAL + p4["MINN.HUB"].cumsum()
            fig_p4.add_trace(go.Scatter(x=dt4, y=eq_mn.values, mode="lines", name=f"MINN.HUB Only (Ensemble AD · 1 MW) [${eq_mn.iloc[-1]:,.0f}]", line=dict(color="#3b82f6", width=2.4)))
        if eq3_series is not None:
            eq3 = STARTING_CAPITAL + eq3_series.cumsum()
            fig_p4.add_trace(go.Scatter(x=dt4, y=eq3.values, mode="lines", name=f"3-Hub Equal (MINN+IL+IN · 0.33 MW × 3) [${eq3.iloc[-1]:,.0f}]", line=dict(color="#f59e0b", width=2.6)))
        fig_p4.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="#475569")
        _desk_layout(fig_p4, height=320, b=86, l=68, yaxis_title="Account Equity ($)", xaxis_title="Operating Date")

        p4_live_html = ""
        if p4_log_path.exists():
            plog = pd.read_parquet(p4_log_path)
            plog = plog[plog["hub"].isin(["MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB"])].copy()
            if not plog.empty:
                plog["interval_start_utc"] = pd.to_datetime(plog["interval_start_utc"], utc=True)
                hub_da_p = Path("data/raw/miso/research_hubs/da_hourly_lmp.parquet")
                hub_rt_p = Path("data/raw/miso/research_hubs/rt_hourly_lmp.parquet")
                if hub_da_p.exists() and hub_rt_p.exists():
                    hda = pd.read_parquet(hub_da_p)
                    hda["interval_start_utc"] = pd.to_datetime(hda["Interval Start"], utc=True)
                    hrt = pd.read_parquet(hub_rt_p)
                    hrt["interval_start_utc"] = pd.to_datetime(hrt["Interval Start"], utc=True)
                    plog = plog.merge(hda[["interval_start_utc", "Location", "LMP"]].rename(columns={"Location": "hub", "LMP": "ada"}).drop_duplicates(["interval_start_utc", "hub"], keep="last"), on=["interval_start_utc", "hub"], how="left")
                    plog = plog.merge(hrt[["interval_start_utc", "Location", "LMP"]].rename(columns={"Location": "hub", "LMP": "art"}).drop_duplicates(["interval_start_utc", "hub"], keep="last"), on=["interval_start_utc", "hub"], how="left")
                else:
                    plog["ada"] = np.nan
                    plog["art"] = np.nan
                today_ct_p4 = pd.Timestamp.now(tz="America/Chicago").strftime("%Y-%m-%d")
                latest_p4_d = str(sorted(plog["operating_date"].unique())[-1])
                pl_t = plog[plog["operating_date"] == latest_p4_d]
                rows_p4 = []
                for hub_n, g in pl_t.groupby("hub"):
                    act_h = int((g["mw_rp"] != 0).sum())
                    dir_g = np.sign(g["mw_rp"].to_numpy(dtype=float))
                    eq_mw = dir_g * g["vol_mult"].to_numpy(dtype=float) * (1.0 / 3.0)
                    exp_p = float(np.sum(eq_mw * g["p50"].to_numpy(dtype=float) - np.abs(eq_mw) * g["fee_mwh"].to_numpy(dtype=float)))
                    fm = float(g["fee_mwh"].iloc[0])
                    if g["ada"].notna().all() and g["art"].notna().all():
                        act_p = float(np.sum(eq_mw * (g["ada"] - g["art"]).to_numpy(dtype=float) - np.abs(eq_mw) * g["fee_mwh"].to_numpy(dtype=float)))
                        act_str = f"<span class='{'pos' if act_p>=0 else 'neg'}'>${act_p:+,.2f}</span>"
                        st_str = "<span class='st-badge st-settled'>Settled</span>"
                    elif latest_p4_d == today_ct_p4:
                        act_str = "—"
                        st_str = "<span class='st-badge st-live'>In Delivery</span>"
                    else:
                        act_str = "—"
                        st_str = "<span class='st-badge st-pre'>Pre-Market</span>"
                    rows_p4.append(
                        f"<tr><td class='mono'><b>{hub_n}</b></td>"
                        f"<td>{st_str}</td>"
                        f"<td class='mono'>33.3%</td>"
                        f"<td class='mono'>{act_h}/24 hrs</td>"
                        f"<td class='mono'>${fm:.2f}/MWh</td>"
                        f"<td class='mono'>${exp_p:+,.2f}</td>"
                        f"<td>{act_str}</td></tr>"
                    )
                p4_live_html = (
                    f"<div class='meta' style='margin:10px 0 6px;'><b>Live 3-Hub Snapshot ({latest_p4_d}, Equal-weight 33.3% each, Dynamic Vol-Fee):</b></div>"
                    "<div class='scroll-x'><table><thead><tr><th>Hub</th><th>Status</th><th>Weight</th><th>Active Hrs</th><th>Dyn Fee</th><th>Est. P&amp;L</th><th>Actual P&amp;L</th></tr></thead>"
                    f"<tbody>{''.join(rows_p4)}</tbody></table></div>"
                )
    # Build live 3-Hub Equal row for Live Model Race table
    p4_race_row_html = ""
    if p4_log_path.exists():
        pl_r = pd.read_parquet(p4_log_path)
        pl_r = pl_r[pl_r["hub"].isin(["MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB"])].copy()
        if not pl_r.empty:
            pl_r["interval_start_utc"] = pd.to_datetime(pl_r["interval_start_utc"], utc=True)
            hub_da_p = Path("data/raw/miso/research_hubs/da_hourly_lmp.parquet")
            hub_rt_p = Path("data/raw/miso/research_hubs/rt_hourly_lmp.parquet")
            if hub_da_p.exists() and hub_rt_p.exists():
                hda = pd.read_parquet(hub_da_p)
                hda["interval_start_utc"] = pd.to_datetime(hda["Interval Start"], utc=True)
                hrt = pd.read_parquet(hub_rt_p)
                hrt["interval_start_utc"] = pd.to_datetime(hrt["Interval Start"], utc=True)
                pl_r = pl_r.merge(hda[["interval_start_utc", "Location", "LMP"]].rename(columns={"Location": "hub", "LMP": "ada"}).drop_duplicates(["interval_start_utc", "hub"], keep="last"), on=["interval_start_utc", "hub"], how="left")
                pl_r = pl_r.merge(hrt[["interval_start_utc", "Location", "LMP"]].rename(columns={"Location": "hub", "LMP": "art"}).drop_duplicates(["interval_start_utc", "hub"], keep="last"), on=["interval_start_utc", "hub"], how="left")
            else:
                pl_r["ada"] = np.nan
                pl_r["art"] = np.nan
            pl_r["eq_mw"] = np.sign(pl_r["mw_rp"].to_numpy(dtype=float)) * pl_r["vol_mult"].to_numpy(dtype=float) * (1.0 / 3.0)
            latest_d_r = str(sorted(pl_r["operating_date"].unique())[-1])
            lt_r = pl_r[pl_r["operating_date"] == latest_d_r]
            exp_r = float(np.sum(lt_r["eq_mw"].to_numpy(dtype=float) * lt_r["p50"].to_numpy(dtype=float) - np.abs(lt_r["eq_mw"].to_numpy(dtype=float)) * lt_r["fee_mwh"].to_numpy(dtype=float)))
            hrs_r = int(lt_r.loc[lt_r["eq_mw"] != 0, "est_he"].nunique())
            s_dates_r = [d for d in sorted(pl_r["operating_date"].unique()) if pl_r.loc[pl_r["operating_date"] == d, ["ada", "art"]].notna().all().all()]
            if s_dates_r:
                sr = pl_r[pl_r["operating_date"].isin(s_dates_r)]
                net_r = sr["eq_mw"].to_numpy(dtype=float) * (sr["ada"] - sr["art"]).to_numpy(dtype=float) - np.abs(sr["eq_mw"].to_numpy(dtype=float)) * sr["fee_mwh"].to_numpy(dtype=float)
                p4_pnl_s = f"${net_r.sum():,.2f}"
                act_mask = sr["eq_mw"].to_numpy(dtype=float) != 0
                p4_wr_s = f"{(net_r[act_mask] > 0).mean()*100:.1f}%" if act_mask.any() else "—"
            else:
                p4_pnl_s = "Pending"
                p4_wr_s = "—"
            p4_race_row_html = (
                "<tr>"
                "<td><span class='pill' style='color:#38bdf8;'>3-Hub Equal (MINN+IL+IN)</span></td>"
                f"<td>{len(s_dates_r)}</td>"
                f"<td>{p4_pnl_s}</td>"
                f"<td>{p4_wr_s}</td>"
                f"<td>{hrs_r} / 24 hrs</td>"
                f"<td>${exp_r:,.2f}</td>"
                "</tr>"
            )

    p4_card_html = (
            "<div class='card'>"
            "<h3>Apples-to-Apples: MINN.HUB Only vs. 3-Hub Equal (MINN + IL + IN · 1 MW Total, Dynamic Vol-Fee)</h3>"
            "<div class='meta' style='margin-bottom:8px;'>Exact same <b>$144,488</b> MINN.HUB Ensemble (AD) vs. <b>3-Hub Equal</b> (<b>$133,716</b>, Sharpe 1.65, MaxDD &minus;$7,690 vs. &minus;$8,217). Louisiana &amp; Michigan dropped after testing weaker.</div>"
            + _fig_html(fig_p4)
            + p4_live_html
            + "</div>"
        )

    # Chart 5: LMP Components
    fig_comp = go.Figure()
    if not fc.empty:
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mec_p50"], name="Energy (MEC)", marker_color="#3b82f6"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mcc_p50"], name="Congestion (MCC)", marker_color="#f59e0b"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mlc_p50"], name="Loss (MLC)", marker_color="#a855f7"))
    _desk_layout(fig_comp, height=295, b=76, yaxis_title="$/MWh", xaxis_title="Hour Ending (Fixed EST)")
    fig_comp.update_layout(barmode="relative")

    # Chart 6: Seasonal DA MAE
    seasons = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"]
    fig_seas = go.Figure()
    for key, lbl, color in [
        ("naive_d1", "Naive D-1", "#64748b"),
        ("direct_resid", "Direct Residual", "#10b981"),
        ("comp_resid", "Comp Residual", "#3b82f6"),
    ]:
        vals = [mm["by_season"][key].get(s, {}).get("mae", None) for s in seasons]
        fig_seas.add_trace(go.Bar(x=seasons, y=vals, name=lbl, marker_color=color))
    _desk_layout(fig_seas, height=295, b=72, yaxis_title="MAE ($/MWh)")
    fig_seas.update_layout(barmode="group")

    # Build monthly backtest breakdown table (from spread_oof.parquet) — active INC (>$2) + Selective DEC (<-$5)
    oof_bt = oof.copy()
    oof_bt["ym"] = pd.to_datetime(oof_bt["operating_date"]).dt.strftime("%Y-%m")
    sp_arr = oof_bt["da_rt_spread"].to_numpy(dtype=float)
    a_mw_bt = _active_mw(oof)
    a_mask = a_mw_bt != 0
    oof_bt["a_active"] = a_mask.astype(int)
    oof_bt["a_net"] = a_mw_bt * sp_arr - np.abs(a_mw_bt) * FEE_PER_MWH
    oof_bt["a_win"] = np.where(a_mask, (oof_bt["a_net"] > 0).astype(int), 0)
    oof_bt["inc_net"] = sp_arr - FEE_PER_MWH
    bt_total_net = float(oof_bt["a_net"].sum())
    bt_ret_pct = (bt_total_net / STARTING_CAPITAL) * 100.0
    bt_daily = oof_bt.groupby("operating_date", sort=True)["a_net"].sum()
    bt_sharpe = float((bt_daily.mean() / bt_daily.std(ddof=1)) * np.sqrt(365.0))
    bt_ending = STARTING_CAPITAL + bt_total_net
    m_grp = oof_bt.groupby("ym", sort=True).agg(
        days=("operating_date", "nunique"),
        active_hrs=("a_active", "sum"),
        wins=("a_win", "sum"),
        a_net=("a_net", "sum"),
        inc_net=("inc_net", "sum"),
    ).reset_index()
    m_grp["cum_eq"] = STARTING_CAPITAL + m_grp["a_net"].cumsum()
    bt_rows_html = "".join(
        f"<tr>"
        f"<td><b>{r['ym']}</b></td>"
        f"<td>{int(r['days'])}</td>"
        f"<td>{int(r['active_hrs'])} hrs</td>"
        f"<td>{(r['wins']/r['active_hrs']*100 if r['active_hrs']>0 else 0):.1f}%</td>"
        f"<td class='{'pos' if r['a_net']>=0 else 'neg'}'>${r['a_net']:,.0f}</td>"
        f"<td>${r['inc_net']:,.0f}</td>"
        f"<td>${r['cum_eq']:,.0f}</td>"
        f"</tr>"
        for _, r in m_grp.iterrows()
    )

    st_inc = sm["strategies"]["inc_filtered_1mw"]
    st_always = sm["strategies"]["always_inc_1mw"]
    comp_m = mm["overall"]["comp_resid"]
    drift = bool(lm.get("drift_alert", False))
    drift_msg = lm.get("drift_message", "Live track record initializing.")
    # Build clickable modals for Latest Forecast, Henry Hub Gas, and DA Model Accuracy
    # 1. Latest Forecast 7-day trend (actual daily means vs. logged daily forecasts)
    fc_trend_fig = go.Figure()
    da_hist_p = Path("data/raw/miso/da_hourly_lmp.parquet")
    if da_hist_p.exists():
        dh = pd.read_parquet(da_hist_p)
        dh["op_d"] = pd.to_datetime(dh["Interval Start"], utc=True).dt.tz_convert("Etc/GMT+5").dt.date
        d_avg = dh.groupby("op_d", sort=True)["LMP"].mean().tail(7)
        fc_trend_fig.add_trace(
            go.Scatter(x=[str(d) for d in d_avg.index], y=d_avg.values, mode="lines+markers", name="Actual Daily Avg DA LMP", line=dict(color="#64748b", width=2), marker=dict(size=5))
        )
    # Overlay prior logged forecasts from daily_forecast_log.parquet
    log_p = reports_dir / "daily_forecast_log.parquet"
    if log_p.exists():
        lg = pd.read_parquet(log_p)
        if not lg.empty and "comp_resid_p50" in lg.columns:
            lg["interval_start_utc"] = pd.to_datetime(lg["interval_start_utc"], utc=True)
            lg["_has_p"] = lg["comp_resid_p50"].notna().astype(int)
            lg = lg.sort_values(["interval_start_utc", "_has_p", "before_cutoff", "issued_at_utc"]).drop_duplicates("interval_start_utc", keep="last")
            f_avg = lg.dropna(subset=["comp_resid_p50"]).groupby("operating_date", sort=True)["comp_resid_p50"].mean().tail(7)
            if not f_avg.empty:
                fc_trend_fig.add_trace(
                    go.Scatter(x=[str(d) for d in f_avg.index], y=f_avg.values, mode="lines+markers", name="Logged Forecast Avg (P50)", line=dict(color="#3b82f6", width=2, dash="dash"), marker=dict(size=7))
                )
    if not fc.empty:
        fc_trend_fig.add_trace(
            go.Scatter(x=[op_day_label], y=[fc_mean], mode="markers+text", name="Latest Forecast (P50)", marker=dict(color="#3b82f6", size=10), text=[f"${fc_mean:.2f}"], textposition="top center", showlegend=False)
        )
    _desk_layout(fc_trend_fig, height=220, b=52, l=50, r=16, yaxis_title="$/MWh")
    fc_modal_html = (
        f"<div class='modal-title'>Latest Forecast — {op_day_label} (MINN.HUB)</div>"
        f"<div class='meta' style='margin-top:8px; line-height:1.55; color:#cbd5e1;'>"
        f"<b>What ${fc_mean:.2f}/MWh means:</b> The 24-hour average of our predicted Day-Ahead wholesale electricity price "
        f"at the MISO Minnesota Hub (<b>MINN.HUB</b>) for <b>{op_day_label}</b>. Individual hours range from "
        f"<b>${fc_min:.2f}</b> to <b>${fc_max:.2f}/MWh</b> (roughly <b>{fc_mean/10:.2f}¢/kWh</b> wholesale before retail delivery)."
        f"</div>"
        f"<div style='margin-top:12px;'><div class='label' style='font-size:0.7rem; color:#6b7280; text-transform:uppercase; margin-bottom:4px;'>7-Day Daily Average: Actual vs. Logged Forecasts</div>"
        f"{_fig_html(fc_trend_fig)}</div>"
        f"<div class='meta' style='margin-top:10px; font-size:0.76rem;'>Sources: "
        f"<a href='https://www.misoenergy.org/markets-and-operations/real-time--market-data/market-reports/' target='_blank' rel='noopener' style='color:#60a5fa;'>MISO Market Reports</a> · "
        f"<a href='https://open-meteo.com/' target='_blank' rel='noopener' style='color:#60a5fa;'>Open-Meteo Weather API</a></div>"
    )

    # 2. Henry Hub Gas 7-day trend
    gas_trend_fig = go.Figure()
    gas_summary_txt = "No Henry Hub data loaded."
    if gas_path.exists():
        g7 = pd.read_parquet(gas_path)
        g7["gas_date"] = pd.to_datetime(g7["gas_date"])
        g7 = g7.sort_values("gas_date").tail(7)
        if len(g7) >= 2:
            cur_g, prev_g, first_g = float(g7["hh_price"].iloc[-1]), float(g7["hh_price"].iloc[-2]), float(g7["hh_price"].iloc[0])
            dod = cur_g - prev_g
            wchg = cur_g - first_g
            gas_summary_txt = (
                f"<b>Latest: ${cur_g:.2f}/MMBtu</b> ({g7['gas_date'].iloc[-1].strftime('%Y-%m-%d')}) · "
                f"1-day: <b>{dod:+.2f}</b> · 7-obs: <b>{wchg:+.2f}</b>. "
                f"Henry Hub is the benchmark US natural gas price—since gas plants frequently set the marginal cost of power in MISO, "
                f"gas spikes push Day-Ahead electricity higher (especially during winter cold snaps). "
                f"Our Challenger model lags gas strictly ≤ D-2 to prevent leakage."
            )
            gas_trend_fig.add_trace(
                go.Scatter(x=g7["gas_date"].dt.strftime("%m-%d"), y=g7["hh_price"], mode="lines+markers", line=dict(color="#f59e0b", width=2.2), marker=dict(size=6), name="Henry Hub Spot")
            )
    _desk_layout(gas_trend_fig, height=220, b=46, l=50, r=16, yaxis_title="$/MMBtu")
    gas_modal_html = (
        f"<div class='modal-title'>Henry Hub Natural Gas Spot Price</div>"
        f"<div class='meta' style='margin-top:8px; line-height:1.55; color:#cbd5e1;'>{gas_summary_txt}</div>"
        f"<div style='margin-top:12px;'><div class='label' style='font-size:0.7rem; color:#6b7280; text-transform:uppercase; margin-bottom:4px;'>Recent 7 Trading Days ($/MMBtu)</div>"
        f"{_fig_html(gas_trend_fig)}</div>"
        f"<div class='meta' style='margin-top:10px; font-size:0.76rem;'>Source: "
        f"<a href='https://fred.stlouisfed.org/series/DHHNGSP' target='_blank' rel='noopener' style='color:#60a5fa;'>FRED — Henry Hub Natural Gas Spot Price (DHHNGSP)</a></div>"
    )

    # 3. DA Model Accuracy explainer modal
    n1_m = mm["overall"]["naive_d1"]
    acc_modal_html = (
        f"<div class='modal-title'>DA Model Accuracy — How It's Measured</div>"
        f"<div class='meta' style='margin-top:8px; line-height:1.55; color:#cbd5e1;'>"
        f"Evaluated across <b>{mm['oof_rows']:,} strictly unseen hours</b> ({mm['folds']} expanding monthly walk-forward folds, zero future peeking)."
        f"</div>"
        f"<table style='margin-top:12px;'>"
        f"<thead><tr><th>Metric</th><th>Model</th><th>Naive D-1</th><th>Plain-English Meaning</th></tr></thead>"
        f"<tbody>"
        f"<tr><td class='mono'><b>MAE</b></td><td class='mono'>${comp_m['mae']:.2f}</td><td class='mono'>${n1_m['mae']:.2f}</td>"
        f"<td style='color:#cbd5e1;'><b>Mean Absolute Error:</b> Average dollar miss per hour. Lower is better (~30% more accurate than guessing yesterday's price).</td></tr>"
        f"<tr><td class='mono'><b>80% Cov</b></td><td class='mono'>{comp_m['coverage_80']*100:.1f}%</td><td class='mono'>—</td>"
        f"<td style='color:#cbd5e1;'><b>Interval Coverage:</b> How often the actual DA price landed inside our shaded P10–P90 band. Ideal target is <b>80.0%</b>.</td></tr>"
        f"<tr><td class='mono'><b>SpikeRec</b></td><td class='mono'>{comp_m['spike_recall']*100:.1f}%</td><td class='mono'>{n1_m['spike_recall']*100:.1f}%</td>"
        f"<td style='color:#cbd5e1;'><b>Spike Recall:</b> Share of extreme hours (&gt;$100/MWh) where our model also predicted &gt;$100/MWh.</td></tr>"
        f"<tr><td class='mono'><b>RMSE</b></td><td class='mono'>${comp_m['rmse']:.2f}</td><td class='mono'>${n1_m['rmse']:.2f}</td>"
        f"<td style='color:#cbd5e1;'><b>Root Mean Squared Error:</b> Penalizes big misses harder than MAE—lower means fewer nasty surprises.</td></tr>"
        f"</tbody></table>"
        f"<div class='meta' style='margin-top:12px; line-height:1.5; color:#9ca3af;'>"
        f"<b>How it's built:</b> Three separate residual gradient-boosted models predict the day-over-day change in "
        f"<b>Energy (MEC)</b>, <b>Congestion (MCC)</b>, and <b>Loss (MLC)</b> from D-1 same hour, then add them back together. "
        f"That lets the model extrapolate during extreme cold snaps and wind-driven drops."
        f"</div>"
    )

    drift_dot = "#ef4444" if drift else "#10b981"
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    last_retrain = rh[-1]["timestamp_utc"][:10] if rh else "Initial fit"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Minnesota Wholesale Power — Day-Ahead Virtual Trading</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 18px 20px 32px;
      background: #0b0e14; color: #d1d5db;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      font-size: 13px; -webkit-font-smoothing: antialiased;
    }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; font-variant-numeric: tabular-nums; }}
    .muted {{ color: #6b7280; }}
    .wrap {{ max-width: 1220px; margin: 0 auto; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      padding-bottom: 12px; margin-bottom: 10px; border-bottom: 1px solid #232a36;
    }}
    h1 {{ margin: 0; font-size: 1.25rem; font-weight: 600; color: #f3f4f6; letter-spacing: -0.01em; }}
    .meta {{ color: #6b7280; font-size: 0.78rem; }}
    .status-strip {{
      display: flex; flex-wrap: wrap; gap: 18px; align-items: center;
      padding: 7px 12px; margin-bottom: 10px;
      background: #131722; border: 1px solid #232a36; border-radius: 3px;
      font-size: 0.76rem; color: #9ca3af;
    }}
    .dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}
    .brief-line {{
      padding: 8px 12px; margin-bottom: 12px;
      background: #131722; border: 1px solid #232a36; border-radius: 3px;
      font-size: 0.82rem; color: #d1d5db; line-height: 1.45;
    }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 1px; background: #232a36; border: 1px solid #232a36; border-radius: 3px;
      margin-bottom: 12px; overflow: hidden;
    }}
    .kpi {{ background: #131722; padding: 12px 14px; }}
    .kpi .label {{ font-size: 0.69rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
    .kpi .value {{
      font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums;
      font-size: 1.22rem; font-weight: 600; margin-top: 4px; color: #f3f4f6;
    }}
    .kpi .sub {{ font-size: 0.73rem; color: #6b7280; margin-top: 3px; font-variant-numeric: tabular-nums; }}
    .card {{
      background: #131722; border: 1px solid #232a36; border-radius: 3px;
      padding: 12px 14px; margin-bottom: 12px; min-width: 0; overflow: hidden;
    }}
    .card .plotly-graph-div, .card .js-plotly-plot {{ width: 100% !important; }}
    .card h3 {{
      margin: 0 0 8px 0; font-size: 0.8rem; font-weight: 600; color: #e5e7eb;
      text-transform: uppercase; letter-spacing: 0.05em;
      padding-bottom: 6px; border-bottom: 1px solid #1e2430;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; font-variant-numeric: tabular-nums; }}
    th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #1e2430; vertical-align: top; }}
    th {{
      color: #6b7280; font-weight: 600; font-size: 0.69rem;
      text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 1px solid #2a3140;
    }}
    .pos {{ color: #10b981; font-family: 'JetBrains Mono', monospace; font-weight: 600; }}
    .neg {{ color: #ef4444; font-family: 'JetBrains Mono', monospace; font-weight: 600; }}
    .pill {{ font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; font-weight: 600; letter-spacing: 0.01em; }}
    .pill-a {{ color: #60a5fa; }}
    .pill-d {{ color: #10b981; }}
    .pill-c {{ color: #f59e0b; }}
    .ledger-row {{ cursor: pointer; transition: background 0.1s ease; }}
    .ledger-row:hover {{ background: #1a202c; }}
    .detail-row {{ display: none; background: #0d1118; }}
    .detail-row.open {{ display: table-row; }}
    .detail-box {{ padding: 10px 14px; border-left: 2px solid #3b82f6; }}
    .tag-buy {{ color: #10b981; font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: 0.76rem; }}
    .btn-link {{ color: #60a5fa; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; text-decoration: none; white-space: nowrap; }}
    .btn-link:hover {{ text-decoration: underline; }}
    .tabs {{ display: flex; gap: 6px; margin-bottom: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 8px; flex-wrap: wrap; }}
    .tab-btn {{
      background: #0d1118; color: #9ca3af; border: 1px solid #232a36; border-radius: 3px;
      padding: 5px 11px; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace;
      cursor: pointer; transition: all 0.12s ease;
    }}
    .tab-btn:hover {{ color: #e5e7eb; border-color: #3b82f6; }}
    .tab-btn.active {{ background: #1e293b; color: #f3f4f6; border-color: #3b82f6; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .st-badge {{
      display: inline-block; padding: 2px 7px; border-radius: 3px; white-space: nowrap;
      font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; font-weight: 600;
      border: 1px solid transparent; letter-spacing: 0.02em;
    }}
    .st-settled {{ color: #10b981; background: rgba(16,185,129,0.08); border-color: rgba(16,185,129,0.28); }}
    .st-live {{ color: #f59e0b; background: rgba(245,158,11,0.08); border-color: rgba(245,158,11,0.28); }}
    .st-pre {{ color: #60a5fa; background: rgba(59,130,246,0.08); border-color: rgba(59,130,246,0.28); }}
    .st-wait {{ color: #9ca3af; background: rgba(156,163,175,0.08); border-color: rgba(156,163,175,0.25); }}
    .yd-strip {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
      gap: 1px; background: #232a36; border: 1px solid #232a36; border-radius: 3px;
      margin-bottom: 12px; overflow: hidden;
    }}
    .yd-strip > div {{ background: #0d1118; padding: 8px 10px; display: flex; flex-direction: column; gap: 2px; font-size: 0.84rem; }}
    .yd-lbl {{ font-size: 0.65rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }}
    .strat-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 10px; margin-bottom: 12px;
    }}
    .strat-card {{
      background: #0d1118; border: 1px solid #232a36; border-radius: 3px;
      padding: 12px 13px; font-size: 0.78rem; color: #d1d5db; line-height: 1.48;
    }}
    .strat-card .s-head {{ font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; font-weight: 600; margin-bottom: 2px; }}
    .strat-card .s-tag {{ font-size: 0.68rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 8px; }}
    .strat-card p {{ margin: 0 0 6px 0; }}
    .strat-card p:last-child {{ margin-bottom: 0; }}
    .strat-card .s-lbl {{ color: #9ca3af; font-weight: 600; }}
    .rule-bar {{
      background: #0d1118; border: 1px solid #232a36; border-radius: 3px;
      padding: 9px 12px; font-size: 0.76rem; color: #d1d5db; line-height: 1.5; margin-bottom: 10px;
    }}
    .scroll-x {{ overflow-x: auto; }}
    details.drawer > summary {{
      cursor: pointer; font-weight: 600; font-size: 0.78rem; color: #60a5fa;
      text-transform: uppercase; letter-spacing: 0.04em;
      list-style: none; padding: 6px 0 2px; border-top: 1px solid #1e2430;
    }}
    details.drawer > summary::-webkit-details-marker {{ display: none; }}
    details.drawer[open] > summary {{ margin-bottom: 10px; }}
    .kpi-click {{ cursor: pointer; transition: background 0.12s ease; }}
    .kpi-click:hover {{ background: #1a202c; }}
    .modal-bg {{
      display: none; position: fixed; inset: 0; z-index: 9999;
      background: rgba(5, 8, 13, 0.8); padding: 24px 16px; overflow-y: auto;
    }}
    .modal-bg.open {{ display: flex; align-items: flex-start; justify-content: center; }}
    .modal-box {{
      width: 100%; max-width: 880px; background: #131722;
      border: 1px solid #2a3140; border-radius: 3px; padding: 18px 20px; position: relative;
    }}
    .modal-title {{ font-size: 0.95rem; font-weight: 600; color: #f3f4f6; text-transform: uppercase; letter-spacing: 0.04em; }}
    .modal-close {{
      position: absolute; top: 12px; right: 14px; background: none; border: 1px solid #2a3140;
      color: #9ca3af; font-size: 0.9rem; cursor: pointer; border-radius: 3px; padding: 2px 8px;
    }}
    .modal-close:hover {{ color: #f3f4f6; border-color: #60a5fa; }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 16px; letter-spacing: 0.02em; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Minnesota Wholesale Power — Day-Ahead Virtual Trading</h1>
        <div class="meta" style="margin-top: 2px;">MISO MINN.HUB · Twin Cities &amp; Upper Midwest · Financial Paper Desk</div>
      </div>
      <div class="meta mono">UPD {updated_utc} · MODEL {last_retrain}</div>
    </header>
    <div class="status-strip mono">
      <span><span class="dot" style="background:{drift_dot};"></span>{drift_msg}</span>
      <span><span class="dot" style="background:{b_col};"></span>RISK: <b style="color:{b_col};">{b_level}</b></span>
      <span>HUB: <b style="color:#e5e7eb;">MINN.HUB</b></span>
      <span>HH GAS: <b style="color:#e5e7eb;">{latest_gas_str}</b></span>
      <span>DA CUTOFF: <b style="color:#e5e7eb;">09:30 CT</b></span>
      <a href="./models.html" style="color:#60a5fa; text-decoration:none; margin-left:auto; font-weight:600;">Model Guide &amp; Math ▸</a>
      <a href="./models.html#evolution" style="color:#9ca3af; text-decoration:none; font-weight:500;">Changelog ▸</a>
    </div>
    {brief_html}
    <div class="kpis">
      <div class="kpi">
        <div class="label">Live Paper Account (A)</div>
        <div class="value">${lps.get('ending_equity', STARTING_CAPITAL):,.0f}</div>
        <div class="sub">Start $100K · {lps.get('settled_days', 0)} settled ({lps.get('return_pct', 0.0):+.2f}%)</div>
      </div>
      <div class="kpi">
        <div class="label">18-Mo Backtest (INC+DEC)</div>
        <div class="value">+${bt_total_net:,.0f}</div>
        <div class="sub">{bt_ret_pct:+.1f}% net · Sharpe {bt_sharpe:.2f} vs. Always INC +${st_always['net_pnl']:,.0f}</div>
      </div>
      <div class="kpi kpi-click" onclick="openModal('fc-modal')" title="Click for forecast details and 7-day trend">
        <div class="label">Latest Forecast ({op_day_label})</div>
        <div class="value">${fc_mean:.2f}/MWh</div>
        <div class="sub">Range ${fc_min:.2f}–${fc_max:.2f} · {inc_count}/24 hrs INC · <span class="btn-link">Details ▸</span></div>
      </div>
      <div class="kpi kpi-click" onclick="openModal('gas-modal')" title="Click for Henry Hub 7-day trend and source">
        <div class="label">Henry Hub Gas (Latest)</div>
        <div class="value">{latest_gas_str}</div>
        <div class="sub">Daily spot (FRED DHHNGSP) · <span class="btn-link">Details ▸</span></div>
      </div>
      <div class="kpi kpi-click" onclick="openModal('acc-modal')" title="Click for metric definitions and methodology">
        <div class="label">DA Model Accuracy</div>
        <div class="value">${comp_m['mae']:.2f} MAE</div>
        <div class="sub">80% Cov: {comp_m['coverage_80']*100:.1f}% · SpikeRec: {comp_m['spike_recall']*100:.1f}% · <span class="btn-link">Details ▸</span></div>
      </div>
      <div class="kpi kpi-click" onclick="openModal('yd-modal')" title="Click to inspect yesterday's settled bids">
        {yd_tile_html}
      </div>
    </div>

    <div class="card">
      <h3>Live Model Race: Baselines (A, D) vs. Ensemble (AD &middot; Vol) vs. 3-Hub Equal</h3>
      <div class="meta" style="margin-bottom: 10px;">
        Leader: <b>{chal.get('leader', 'Pending live settlement')}</b> · Latest day: {chal.get('latest_date', op_day_label)}
      </div>
      <div class="scroll-x">
        <table>
          <thead><tr><th>Model</th><th>Settled Days</th><th>Live Net P&amp;L</th><th>Win Rate</th><th>Latest Bids</th><th>Est. Latest P&amp;L</th></tr></thead>
          <tbody>
            <tr>
              <td><span class="pill pill-a">Model A (Base)</span></td>
              <td>{chal.get('model_a', {}).get('settled_days', 0)}</td>
              <td>${chal.get('model_a', {}).get('net_pnl', 0.0):,.2f}</td>
              <td>{f"{chal['model_a']['win_rate']*100:.1f}%" if chal.get('model_a', {}).get('win_rate') is not None else "—"}</td>
              <td>{chal.get('model_a', {}).get('active_hrs_latest', 0)} / 24 hrs</td>
              <td>${chal.get('model_a', {}).get('exp_latest', 0.0):,.2f}</td>
            </tr>
            <tr>
              <td><span class="pill pill-d">Model D (Solar+Outages)</span></td>
              <td>{chal.get('model_d', {}).get('settled_days', 0)}</td>
              <td>${chal.get('model_d', {}).get('net_pnl', 0.0):,.2f}</td>
              <td>{f"{chal['model_d']['win_rate']*100:.1f}%" if chal.get('model_d', {}).get('win_rate') is not None else "—"}</td>
              <td>{chal.get('model_d', {}).get('active_hrs_latest', 0)} / 24 hrs</td>
              <td>${chal.get('model_d', {}).get('exp_latest', 0.0):,.2f}</td>
            </tr>
            <tr>
              <td><span class="pill pill-c">Ensemble (AD &middot; Vol-Sized)</span></td>
              <td>{chal.get('challenger', {}).get('settled_days', 0)}</td>
              <td>${chal.get('challenger', {}).get('net_pnl', 0.0):,.2f}</td>
              <td>{f"{chal['challenger']['win_rate']*100:.1f}%" if chal.get('challenger', {}).get('win_rate') is not None else "—"}</td>
              <td>{chal.get('challenger', {}).get('active_hrs_latest', 0)} / 24 hrs</td>
              <td>${chal.get('challenger', {}).get('exp_latest', 0.0):,.2f}</td>
            </tr>
            {p4_race_row_html}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h3>Paper-Trade Profit &amp; Loss</h3>
      <div class="tabs">
        <button class="tab-btn active" onclick="switchTab('tab-latest', this)">Active / Pending</button>
        <button class="tab-btn" onclick="switchTab('tab-yd', this)">Yesterday (Settled)</button>
        <button class="tab-btn" onclick="switchTab('tab-hist', this)">All History (1 Row/Day)</button>
      </div>
      <div class="tab-panel active" id="tab-latest">
        <div class="meta" style="margin-bottom: 8px;"><b>Pre-Market</b> = upcoming bids due 09:30 CT today · <b>In Delivery</b> = locked yesterday, delivering today (click any row for hourly bids)</div>
        <div class="scroll-x">
          <table>
            <thead><tr><th>Date</th><th>Model</th><th>Status</th><th>Bids</th><th>Est. P&amp;L</th><th>Actual P&amp;L</th><th>Details</th></tr></thead>
            <tbody>{ledger_latest_html}</tbody>
          </table>
        </div>
      </div>
      <div class="tab-panel" id="tab-yd">
        <div class="meta" style="margin-bottom: 8px;">Most recent settled operating day (click any row for outcome breakdown)</div>
        <div class="scroll-x">
          <table>
            <thead><tr><th>Date</th><th>Model</th><th>Status</th><th>Bids</th><th>Est. P&amp;L</th><th>Actual P&amp;L</th><th>Details</th></tr></thead>
            <tbody>{ledger_yd_html}</tbody>
          </table>
        </div>
      </div>
      <div class="tab-panel" id="tab-hist">
        <div class="meta" style="margin-bottom: 8px;">Compact daily summary (up to 30 days) — net P&amp;L after $0.50/MWh fee</div>
        <div class="scroll-x">
          <table>
            <thead><tr><th>Date</th><th>Status</th><th>Model A</th><th>Model D</th><th>Ensemble</th></tr></thead>
            <tbody>{ledger_hist_html}</tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Active Alerts &amp; Market Headlines (Situational Check — Not Fed Into ML)</h3>
      <div class="meta" style="margin-bottom: 10px;">Refreshed {news.get('fetched_at_utc', 'N/A')} · Regional (NWS / NNG Pipeline / MN / MISO) + Natural Gas / LNG</div>
      {alert_html}
      <ul style="margin: 6px 0 0 0; padding-left: 18px; list-style: none;">{hl_html}</ul>
    </div>
    <div class="card">
      <h3>MINN.HUB DA LMP 24-Hour Forecast — {op_day_label} (Green Shaded = Model A INC Hours)</h3>
      {_fig_html(fig_fc, include_plotlyjs="cdn")}
    </div>
    <div class="card">
      <h3>Regional Wind Forecast (MISO North MW &amp; 4-Station 100m Wind Speed)</h3>
      {_fig_html(fig_wind)}
    </div>
    <div class="card">
      <h3>Henry Hub Daily Natural Gas Spot Price (Trailing 180 Days, $/MMBtu)</h3>
      {_fig_html(fig_gas)}
    </div>
    <div class="card">
      <h3>$100,000 Paper Account Backtest — Cumulative Equity (540 OOS Days, Dynamic Vol-Fee $0.50–$5.00/MWh)</h3>
      {_fig_html(fig_eq)}
      <div style="margin-top:10px; padding-top:10px; border-top:1px solid #1e2430; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
        <span class="meta">Want the plain-English intuition &amp; exact math behind <code>p50</code>, <code>spike_prob</code>, vol-sizing, and an interactive simulator?</span>
        <a href="./models.html" style="display:inline-block; padding:5px 11px; border-radius:3px; background:#1e293b; border:1px solid #3b82f6; color:#93c5fd; text-decoration:none; font-family:'JetBrains Mono',monospace; font-size:0.75rem; font-weight:600;">Open Full Model Guide ▸</a>
      </div>
      <details class="drawer" style="margin-top: 10px;" ontoggle="resizeAllPlots()">
        <summary>▸ View Model Strategies &amp; Inputs</summary>
        <div class="strat-grid">
          <div class="strat-card" style="border-top: 2px solid #3b82f6;">
            <div class="s-head pill-a">Model A (Base)</div>
            <div class="s-tag">86 features · Market + Weather</div>
            <p><span class="s-lbl">Thesis:</span> Captures baseline DA&minus;RT spread behavior from price history, regional demand, and wind-corridor weather.</p>
            <p><span class="s-lbl">Inputs:</span> <code>MINN.HUB</code> DA/RT lags (&ge;48h for RT), LRZ1/MISO load forecast (MTLF), <code>KMSP</code> temp/humidity, 4-station hub-height wind (Fargo, Sioux Falls, Worthington, Mason City), calendar &amp; hour features.</p>
            <p><span class="s-lbl">Blind spot:</span> Cannot see utility-scale solar ramps or planned/forced generation outages.</p>
            <p class="mono" style="color:#9ca3af; font-size:0.73rem;">540d OOS: +$31,720 &middot; Sharpe 1.83 &middot; DD -$7,018</p>
          </div>
          <div class="strat-card" style="border-top: 2px solid #10b981;">
            <div class="s-head pill-d">Model D (Solar+Outages)</div>
            <div class="s-tag">97 features · Physical Supply Layer</div>
            <p><span class="s-lbl">Thesis:</span> Layers physical supply constraints on top of Model A to spot tight grid hours before Real-Time clears.</p>
            <p><span class="s-lbl">What's added (+11):</span> MISO <code>MOM</code> North/MISO <b>solar forecast &amp; 1h solar ramp</b> + <b>generation outage forecasts</b> (Planned, Forced, Unplanned, Derated MW).</p>
            <p><span class="s-lbl">Trade-off:</span> Highest standalone P&amp;L and catches outage-driven tightness; slightly more sensitive to outage reporting noise.</p>
            <p class="mono" style="color:#9ca3af; font-size:0.73rem;">540d OOS: +$36,191 &middot; Sharpe 2.02 &middot; DD -$7,131</p>
          </div>
          <div class="strat-card" style="border-top: 2px solid #f59e0b;">
            <div class="s-head pill-c">Ensemble (AD · Vol-Sized)</div>
            <div class="s-tag">50% A + 50% D · D&minus;2 Vol Sizing (0.5&ndash;1.5 MW)</div>
            <p><span class="s-lbl">Thesis:</span> Averages our two strongest signals (zero tuned weights) and scales size by strictly leak-free <code>D&minus;2</code> daily spread volatility: <code>clip(l2std / $20, 0.5, 1.5) MW</code>.</p>
            <p><span class="s-lbl">Why vol-sized:</span> Sizes down to 0.5 MW on calm days (small edge) and up to 1.5 MW after volatile days when utilities overpay for DA insurance (0.66 avg MW).</p>
            <p><span class="s-lbl">Trade-off:</span> Strongest risk-adjusted curve in 540d OOS&mdash;beats flat 1 MW in 2025, 2026, and ex-Jan-2026 using <i>less</i> average exposure.</p>
            <p class="mono" style="color:#9ca3af; font-size:0.73rem;">540d OOS: +$52,524 &middot; Sharpe 2.26 &middot; DD -$6,950</p>
          </div>
        </div>
        <div class="rule-bar">
          <b>Shared Execution Rule (All 3 Models, 1 MW flat, $0.50/MWh fee):</b>
          &nbsp;<span class="tag-buy">INC (+1 MW)</span> when <code>spread_p50 &gt; +$2.00</code> &amp; <code>spike_prob &lt; 15%</code>
          &nbsp;&middot;&nbsp;<span style="color:#60a5fa; font-family:JetBrains Mono,monospace; font-weight:600;">DEC (&minus;1 MW)</span> when <code>spread_p50 &lt; &minus;$5.00</code> &amp; <code>spike_prob &lt; 15%</code>
          &nbsp;&middot;&nbsp;<span style="color:#9ca3af; font-family:JetBrains Mono,monospace;">SKIP</span> when <code>spike_prob &ge; 15%</code>.
          <br><b>Always INC (grey baseline):</b> Blindly sells 1 MW DA every hour with no filtering&mdash;collects the raw DA&gt;RT premium but absorbs every spike (e.g. &minus;$6,449 on Sep 17, 2026).
        </div>
        <div class="meta" style="margin-bottom: 10px;"><b>Tested &amp; Excluded (540d OOS):</b> <code>B_wind_netload</code> (Sharpe 0.88), <code>C_gas_heatrate</code> (Sharpe 0.69), <code>ILLINOIS.HUB</code> spread (Sharpe 0.81), symmetric <code>LogReg</code> spike veto (filtered winning post-spike INCs), and forced extreme-weather <code>DEC</code> overrides (lowered P&amp;L &amp; Sharpe).</div>
        <details class="drawer" ontoggle="resizeAllPlots()">
          <summary>▸ View Diagnostic Charts (LMP Components &amp; Seasonal MAE)</summary>
          <div style="margin-bottom: 18px;">
            <h3 style="margin-top: 6px;">Predicted LMP Components (MEC + MCC + MLC)</h3>
            {_fig_html(fig_comp)}
          </div>
          <div>
            <h3>Walk-Forward Out-of-Sample DA MAE by Season ($/MWh)</h3>
            {_fig_html(fig_seas)}
          </div>
        </details>
      </details>
    </div>
    {p4_card_html}
    <footer>Paper trading only · Public MISO, Open-Meteo &amp; FRED data · Automated daily at 12:17 UTC (6:17 AM CST) via GitHub Actions</footer>
  </div>
  <div class="modal-bg" id="yd-modal" onclick="if(event.target===this)closeModals()">
    <div class="modal-box">
      <button class="modal-close" onclick="closeModals()">✕</button>
      {yd_modal_html}
    </div>
  </div>
  <div class="modal-bg" id="fc-modal" onclick="if(event.target===this)closeModals()">
    <div class="modal-box">
      <button class="modal-close" onclick="closeModals()">✕</button>
      {fc_modal_html}
    </div>
  </div>
  <div class="modal-bg" id="gas-modal" onclick="if(event.target===this)closeModals()">
    <div class="modal-box">
      <button class="modal-close" onclick="closeModals()">✕</button>
      {gas_modal_html}
    </div>
  </div>
  <div class="modal-bg" id="acc-modal" onclick="if(event.target===this)closeModals()">
    <div class="modal-box">
      <button class="modal-close" onclick="closeModals()">✕</button>
      {acc_modal_html}
    </div>
  </div>
  <script>
    function switchTab(id, btn) {{
      var scope = btn ? (btn.closest('.card, .modal-box') || document) : document;
      scope.querySelectorAll('.tab-panel').forEach(function(p) {{ p.classList.remove('active'); }});
      scope.querySelectorAll('.tab-btn').forEach(function(b) {{ b.classList.remove('active'); }});
      var panel = document.getElementById(id);
      if (panel) panel.classList.add('active');
      if (btn) btn.classList.add('active');
    }}
    function openModal(id) {{
      var el = document.getElementById(id);
      if (!el) return;
      el.classList.add('open');
      setTimeout(resizeAllPlots, 20);
    }}
    function closeModals() {{
      document.querySelectorAll('.modal-bg.open').forEach(function(el) {{
        el.classList.remove('open');
      }});
    }}
    document.addEventListener('keydown', function(e) {{ if (e.key === 'Escape') closeModals(); }});
    function toggleDetail(idx) {{
      const row = document.getElementById('det-' + idx);
      const lbl = document.getElementById('lbl-' + idx);
      if (!row) return;
      const open = row.classList.toggle('open');
      if (lbl) lbl.textContent = open ? 'Hide bids ▴' : 'View bids ▾';
    }}
    function resizeAllPlots() {{
      if (window.Plotly) {{
        document.querySelectorAll('.plotly-graph-div').forEach(function(el) {{
          Plotly.Plots.resize(el);
        }});
      }}
    }}
    window.addEventListener('load', resizeAllPlots);
  </script>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_out = docs_dir / "index.html"
    docs_out.write_text(html)
    (reports_dir / "dashboard.html").write_text(html)
    from build_models_page import build_models_page
    build_models_page(reports_dir=reports_dir, docs_dir=docs_dir)
    logger.info("Built upgraded v2 dashboard -> %s", docs_out)
    return docs_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_dashboard()
