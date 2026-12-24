"""Build a self-contained interactive Plotly dashboard (`docs/index.html`).

Focused on pure-financial MISO MINN.HUB Day-Ahead Virtual Trading (INC/DEC)
with a $100,000 paper account ($0.50/MWh fee), reusing v1 DA forecast curves,
LMP component breakdowns, and seasonal MAE diagnostics.

Writes:
  - docs/index.html (served by free GitHub Pages)
  - reports/dashboard.html (local copy)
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


def _compute_equity_series(oof: pd.DataFrame, mw: np.ndarray) -> pd.Series:
    net = mw * oof["da_rt_spread"].to_numpy(dtype=float) - np.abs(mw) * FEE_PER_MWH
    daily = pd.DataFrame({"operating_date": oof["operating_date"], "net": net}).groupby("operating_date", sort=True)["net"].sum()
    return STARTING_CAPITAL + daily.cumsum()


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
    ledger_csv_path = reports_dir / "live_paper_ledger.csv"
    ledger_df = pd.read_csv(ledger_csv_path).tail(14) if ledger_csv_path.exists() else pd.DataFrame()

    # Load per-hour forecast + actual DA/RT for expandable day drawers
    log_path = reports_dir / "daily_forecast_log.parquet"
    da_path = Path("data/raw/miso/da_hourly_lmp.parquet")
    rt_path = Path("data/raw/miso/rt_hourly_lmp.parquet")
    hourly_detail: dict[str, pd.DataFrame] = {}
    if log_path.exists():
        ldf = pd.read_parquet(log_path)
        if not ldf.empty:
            ldf["interval_start_utc"] = pd.to_datetime(ldf["interval_start_utc"], utc=True)
            has_sp = ldf["spread_p50"].notna().astype(int) if "spread_p50" in ldf.columns else pd.Series(0, index=ldf.index)
            ldf["_rank"] = has_sp * 10 + ldf["comp_resid_p50"].notna().astype(int) * 2 + ldf["before_cutoff"].astype(int)
            ldf = ldf.sort_values(["interval_start_utc", "_rank", "issued_at_utc"]).drop_duplicates("interval_start_utc", keep="last").drop(columns=["_rank"])
            if da_path.exists():
                da_df = pd.read_parquet(da_path)
                da_df["interval_start_utc"] = pd.to_datetime(da_df["Interval Start"], utc=True)
                ldf = ldf.merge(da_df[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
            else:
                ldf["actual_da"] = np.nan
            if rt_path.exists():
                rt_df = pd.read_parquet(rt_path)
                rt_df["interval_start_utc"] = pd.to_datetime(rt_df["Interval Start"], utc=True)
                ldf = ldf.merge(rt_df[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_rt"}).drop_duplicates("interval_start_utc", keep="last"), on="interval_start_utc", how="left")
            else:
                ldf["actual_rt"] = np.nan
            for op_d, grp in ldf.groupby("operating_date"):
                hourly_detail[str(op_d)] = grp.sort_values("est_he").copy()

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

    # Chart 1: Latest 24-hour forecast curve (highlighting recommended INC hours)
    fig_fc = go.Figure()
    if not fc.empty:
        x = fc["est_he"]
        fig_fc.add_trace(go.Scatter(x=x, y=fc["comp_resid_p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_fc.add_trace(
            go.Scatter(
                x=x, y=fc["comp_resid_p10"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(59, 130, 246, 0.22)", name="DA P10–P90",
            )
        )
        fig_fc.add_trace(go.Scatter(x=x, y=fc["comp_resid_p50"], mode="lines+markers", line=dict(color="#2563eb", width=2.5), name="DA P50 (comp_resid)"))
        fig_fc.add_trace(go.Scatter(x=x, y=fc["da_lmp_lag_24h"], mode="lines", line=dict(color="#94a3b8", width=1.5, dash="dot"), name="Prior Day Actual (D-1)"))
        if "bid_side" in fc.columns:
            for h in fc.loc[fc["bid_side"] == "INC", "est_he"].astype(int):
                fig_fc.add_vrect(x0=h - 0.45, x1=h + 0.45, fillcolor="rgba(16, 185, 129, 0.14)", line_width=0)
    fig_fc.update_layout(
        xaxis_title="Hour Ending (Fixed EST)", yaxis_title="$/MWh",
        template="plotly_dark", height=380, margin=dict(l=55, r=20, t=20, b=85),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )

    # Chart 2: $100K Virtual Trading Account Backtest Equity Curves
    p50 = oof["spread_p50"].to_numpy(dtype=float)
    width = np.clip((oof["spread_p90"] - oof["spread_p10"]).to_numpy(dtype=float), 1.0, None)
    sp = oof["spike_prob"].to_numpy(dtype=float)

    eq_always = _compute_equity_series(oof, np.ones(len(oof)))
    eq_p50 = _compute_equity_series(oof, np.where(p50 > 2.0, 1.0, np.where(p50 < -2.0, -1.0, 0.0)))
    eq_inc_f = _compute_equity_series(oof, np.where((p50 > 2.0) & (sp < 0.15), 1.0, 0.0))
    raw_sz = np.clip(20.0 / width, 0.5, 3.0)
    eq_rs = _compute_equity_series(oof, np.where((p50 > 3.0) & (sp < 0.15), raw_sz, np.where((p50 < -3.0) & (sp < 0.15), -raw_sz, 0.0)))

    fig_eq = go.Figure()
    dt_eq = pd.to_datetime(eq_always.index)
    for eq, lbl, color, lw in [
        (eq_inc_f, "INC Only + Spike Filter (1 MW) [Primary]", "#3b82f6", 2.6),
        (eq_p50, "Spread P50 INC/DEC (1 MW)", "#10b981", 1.8),
        (eq_rs, "Risk-Sized INC/DEC (0.5–3 MW)", "#f59e0b", 1.8),
        (eq_always, "Always INC Benchmark (1 MW)", "#94a3b8", 1.5),
    ]:
        fig_eq.add_trace(go.Scatter(x=dt_eq, y=eq.values, mode="lines", name=lbl, line=dict(color=color, width=lw)))
    fig_eq.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="#475569")
    fig_eq.update_layout(
        xaxis_title="Operating Date", yaxis_title="Account Equity ($)",
        template="plotly_dark", height=380, margin=dict(l=65, r=20, t=20, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )

    # Chart 3: Predicted LMP components
    fig_comp = go.Figure()
    if not fc.empty:
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mec_p50"], name="Energy (MEC)", marker_color="#3b82f6"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mcc_p50"], name="Congestion (MCC)", marker_color="#f59e0b"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mlc_p50"], name="Loss (MLC)", marker_color="#a855f7"))
    fig_comp.update_layout(
        xaxis_title="Hour Ending (Fixed EST)", yaxis_title="$/MWh", barmode="relative",
        template="plotly_dark", height=320, margin=dict(l=55, r=20, t=20, b=80),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
    )

    # Chart 4: Seasonal DA MAE
    seasons = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"]
    fig_seas = go.Figure()
    for key, lbl, color in [
        ("naive_d1", "Naive D-1", "#64748b"),
        ("direct_resid", "Direct Residual", "#10b981"),
        ("comp_resid", "Comp Residual", "#3b82f6"),
    ]:
        vals = [mm["by_season"][key].get(s, {}).get("mae", None) for s in seasons]
        fig_seas.add_trace(go.Bar(x=seasons, y=vals, name=lbl, marker_color=color))
    fig_seas.update_layout(
        yaxis_title="MAE ($/MWh)", barmode="group",
        template="plotly_dark", height=320, margin=dict(l=55, r=20, t=20, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
    )

    # Build expandable daily virtual-bid ledger rows
    ledger_rows_html = ""
    if ledger_df.empty:
        ledger_rows_html = "<tr><td colspan='6'>No virtual bid days logged yet.</td></tr>"
    else:
        parts: list[str] = []
        for idx, (_, r) in enumerate(ledger_df.iloc[::-1].iterrows()):
            op_d = str(r["operating_date"])
            badge = "Settled" if r["status"] == "settled" else "Pending"
            an = r["actual_net_pnl"]
            en = r["exp_net_pnl"]
            cls = "pos" if pd.notna(an) and an >= 0 else ("neg" if pd.notna(an) else "")
            an_str = f"${an:,.2f}" if pd.notna(an) else "Pending"

            detail_trs: list[str] = []
            hdf = hourly_detail.get(op_d)
            if hdf is not None:
                for _, hr in hdf.iterrows():
                    side = str(hr.get("bid_side", "SKIP"))
                    mw_v = float(hr.get("bid_mw", 0.0) or 0.0)
                    if side == "SKIP" or mw_v == 0:
                        continue
                    he = int(hr["est_he"])
                    ct_lbl = str(hr["interval_start_ct"]).replace(" CST", "").replace(" CDT", "")[-5:]
                    sp50 = float(hr["spread_p50"]) if pd.notna(hr.get("spread_p50")) else 0.0
                    sprob = float(hr["spike_prob"]) * 100.0 if pd.notna(hr.get("spike_prob")) else 0.0
                    ada = hr.get("actual_da")
                    art = hr.get("actual_rt")
                    if pd.notna(ada) and pd.notna(art):
                        da_s = f"${float(ada):.2f}"
                        rt_s = f"${float(art):.2f}"
                        pnl_v = mw_v * (float(ada) - float(art)) - abs(mw_v) * FEE_PER_MWH
                        pcls = "pos" if pnl_v >= 0 else "neg"
                        pnl_s = f"<span class='{pcls}'>${pnl_v:,.2f}</span>"
                    else:
                        da_s = rt_s = "—"
                        pnl_s = "Pending"
                    detail_trs.append(
                        f"<tr><td>HE {he} ({ct_lbl} CT)</td><td><span class='tag-buy'>{side}</span></td>"
                        f"<td>{mw_v:.1f} MW</td><td>${sp50:.2f}</td><td>{sprob:.1f}%</td>"
                        f"<td>{da_s}</td><td>{rt_s}</td><td>${abs(mw_v)*FEE_PER_MWH:.2f}</td><td>{pnl_s}</td></tr>"
                    )

            detail_table = (
                "<table style='margin-top:8px;'>"
                "<thead><tr><th>Hour</th><th>Bid</th><th>Size</th><th>Pred Spread</th><th>Spike Risk</th><th>DA Clear</th><th>RT Settle</th><th>Fee</th><th>Net P&amp;L</th></tr></thead>"
                f"<tbody>{''.join(detail_trs) or '<tr><td colspan=\"9\">Skipped all hours (low edge or high spike risk).</td></tr>'}</tbody></table>"
            )
            parts.append(
                f"<tr class='ledger-row' onclick='toggleDetail({idx})'>"
                f"<td><b>{op_d}</b></td><td>{badge}</td><td>{int(r['active_hours'])} / 24 hrs</td>"
                f"<td>${en:,.2f}</td><td class='{cls}'>{an_str}</td>"
                f"<td><span class='btn-link' id='lbl-{idx}'>View bids ▾</span></td></tr>"
                f"<tr class='detail-row' id='det-{idx}'><td colspan='6'><div class='detail-box'>"
                f"<div style='font-size:0.84rem; color:#cbd5e1;'><b>Virtual Bids — {op_d}</b> (INC = Sell DA / Automatically Settle RT · $0.50/MWh fee)</div>"
                f"{detail_table}</div></td></tr>"
            )
        ledger_rows_html = "".join(parts)

    st_inc = sm["strategies"]["inc_filtered_1mw"]
    st_always = sm["strategies"]["always_inc_1mw"]
    st_rs = sm["strategies"]["risk_sized_inc_dec"]
    comp_m = mm["overall"]["comp_resid"]
    drift = bool(lm.get("drift_alert", False))
    drift_msg = lm.get("drift_message", "Live track record initializing.")
    banner_bg = "#7f1d1d" if drift else "#064e3b"
    banner_border = "#ef4444" if drift else "#10b981"
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    last_retrain = rh[-1]["timestamp_utc"][:10] if rh else "Initial Phase 3 fit"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MISO MINN.HUB — Virtual DA Trading Dashboard</title>
  <style>
    body {{ margin: 0; padding: 24px; background: #0f172a; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; margin-bottom: 16px; }}
    h1 {{ margin: 0; font-size: 1.5rem; color: #f8fafc; }}
    .meta {{ color: #94a3b8; font-size: 0.86rem; }}
    .banner {{ padding: 10px 14px; border-radius: 8px; margin-bottom: 18px; background: {banner_bg}; border: 1px solid {banner_border}; font-size: 0.9rem; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
    .kpi .label {{ font-size: 0.76rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 1.32rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
    .kpi .sub {{ font-size: 0.79rem; color: #94a3b8; margin-top: 3px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 16px; min-width: 0; overflow: hidden; }}
    .card .plotly-graph-div, .card .js-plotly-plot {{ width: 100% !important; }}
    .card h3 {{ margin: 0 0 8px 0; font-size: 1rem; font-weight: 600; color: #f8fafc; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }}
    th {{ color: #94a3b8; font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }}
    .pos {{ color: #34d399; font-weight: 600; }}
    .neg {{ color: #f87171; font-weight: 600; }}
    .ledger-row {{ cursor: pointer; }}
    .ledger-row:hover {{ background: rgba(59, 130, 246, 0.12); }}
    .detail-row {{ display: none; background: #0f172a; }}
    .detail-row.open {{ display: table-row; }}
    .detail-box {{ padding: 12px 14px; border-left: 3px solid #3b82f6; }}
    .tag-buy {{ color: #34d399; font-weight: 600; }}
    .btn-link {{ color: #60a5fa; font-size: 0.82rem; text-decoration: underline; }}
    .scroll-x {{ overflow-x: auto; }}
    footer {{ color: #64748b; font-size: 0.8rem; text-align: center; margin-top: 20px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>MISO MINN.HUB — Pure Financial DA Virtual Trading</h1>
      <div class="meta">Updated {updated_utc} · Last model check: {last_retrain}</div>
    </header>
    <div class="banner">{drift_msg}</div>
    <div class="kpis">
      <div class="kpi">
        <div class="label">Live Paper Account</div>
        <div class="value">${lps.get('ending_equity', STARTING_CAPITAL):,.0f}</div>
        <div class="sub">Start $100K · {lps.get('settled_days', 0)} settled days ({lps.get('return_pct', 0.0):+.2f}%)</div>
      </div>
      <div class="kpi">
        <div class="label">18-Mo Backtest (INC+Filter)</div>
        <div class="value">+${st_inc['net_pnl']:,.0f}</div>
        <div class="sub">{st_inc['return_pct']:+.1f}% net ($0.50/MWh fee) vs. Always INC +${st_always['net_pnl']:,.0f}</div>
      </div>
      <div class="kpi">
        <div class="label">Risk Metrics (Primary)</div>
        <div class="value">Sharpe {st_inc['sharpe_daily']:.2f}</div>
        <div class="sub">MaxDD ${st_inc['max_drawdown']:,.0f} · CVaR95 ${st_inc['daily_cvar_95']:,.0f} · Risk-Sized Sharpe {st_rs['sharpe_daily']:.2f}</div>
      </div>
      <div class="kpi">
        <div class="label">Latest Forecast ({op_day_label})</div>
        <div class="value">${fc_mean:.2f}/MWh</div>
        <div class="sub">Range ${fc_min:.2f}–${fc_max:.2f} · {inc_count}/24 hrs INC</div>
      </div>
      <div class="kpi">
        <div class="label">DA Model Accuracy</div>
        <div class="value">${comp_m['mae']:.2f} MAE</div>
        <div class="sub">80% Cov: {comp_m['coverage_80']*100:.1f}% · SpikeRec: {comp_m['spike_recall']*100:.1f}%</div>
      </div>
    </div>

    <div class="card">
      <h3>Live Model Race: Model A (Baseline) vs. Challenger (Wind + Gas Ensemble)</h3>
      <div class="meta" style="margin-bottom: 10px;">
        Leader: <b>{chal.get('leader', 'Pending live settlement')}</b> · Latest day: {chal.get('latest_date', op_day_label)}
      </div>
      <table>
        <thead>
          <tr><th>Model</th><th>Settled Days</th><th>Live Net P&amp;L</th><th>Win Rate</th><th>Latest Active Bids</th><th>Est. Latest P&amp;L</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Model A — Baseline</b> (86 feats, live)</td>
            <td>{chal.get('model_a', {}).get('settled_days', 0)}</td>
            <td>${chal.get('model_a', {}).get('net_pnl', 0.0):,.2f}</td>
            <td>{f"{chal['model_a']['win_rate']*100:.1f}%" if chal.get('model_a', {}).get('win_rate') is not None else "—"}</td>
            <td>{chal.get('model_a', {}).get('active_hrs_latest', 0)} / 24 hrs</td>
            <td>${chal.get('model_a', {}).get('exp_latest', 0.0):,.2f}</td>
          </tr>
          <tr>
            <td><b>Challenger — ENS_ABC</b> (Wind + Gas)</td>
            <td>{chal.get('challenger', {}).get('settled_days', 0)}</td>
            <td>${chal.get('challenger', {}).get('net_pnl', 0.0):,.2f}</td>
            <td>{f"{chal['challenger']['win_rate']*100:.1f}%" if chal.get('challenger', {}).get('win_rate') is not None else "—"}</td>
            <td>{chal.get('challenger', {}).get('active_hrs_latest', 0)} / 24 hrs</td>
            <td>${chal.get('challenger', {}).get('exp_latest', 0.0):,.2f}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <h3>$100,000 Paper Account Backtest — Cumulative Equity (540 Out-of-Sample Days, $0.50/MWh Fee)</h3>
      {_fig_html(fig_eq, include_plotlyjs="cdn")}
    </div>
    <div class="card">
      <h3>MINN.HUB DA LMP 24-Hour Forecast — {op_day_label} (Green Shaded = Recommended INC Hours)</h3>
      {_fig_html(fig_fc)}
    </div>
    <div class="card">
      <h3>Paper-Trade Profit &amp; Loss (Click any day to inspect every hourly virtual bid)</h3>
      <div class="meta" style="margin-bottom: 10px;">
        Primary Strategy: <b>INC Only + Spike Filter (1 MW)</b> · Fees: $0.50/MWh · Live Settled: {lps.get('settled_days', 0)} days · Pending: {lps.get('pending_days', 0)} days
      </div>
      <div class="scroll-x">
        <table>
          <thead>
            <tr><th>Date</th><th>Status</th><th>Active Bids</th><th>Est. Net P&amp;L</th><th>Actual Net P&amp;L</th><th>Details</th></tr>
          </thead>
          <tbody>{ledger_rows_html}</tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h3>Predicted LMP Components (MEC + MCC + MLC)</h3>
      {_fig_html(fig_comp)}
    </div>
    <div class="card">
      <h3>Walk-Forward Out-of-Sample DA MAE by Season ($/MWh)</h3>
      {_fig_html(fig_seas)}
    </div>
    <footer>Paper trading only · Public MISO &amp; Open-Meteo data · Automated daily at 13:00 UTC via GitHub Actions</footer>
  </div>
  <script>
    function toggleDetail(idx) {{
      const row = document.getElementById('det-' + idx);
      const lbl = document.getElementById('lbl-' + idx);
      if (!row) return;
      const open = row.classList.toggle('open');
      if (lbl) lbl.textContent = open ? 'Hide bids ▴' : 'View bids ▾';
    }}
    window.addEventListener('load', function() {{
      if (window.Plotly) {{
        document.querySelectorAll('.plotly-graph-div').forEach(function(el) {{
          Plotly.Plots.resize(el);
        }});
      }}
    }});
  </script>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_out = docs_dir / "index.html"
    docs_out.write_text(html)
    (reports_dir / "dashboard.html").write_text(html)
    logger.info("Built v2 virtual trading dashboard -> %s", docs_out)
    return docs_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_dashboard()
