"""Build a static, self-contained interactive Plotly dashboard (`docs/index.html`).

Reads:
  - reports/daily_forecasts/forecast_*.csv (latest operating day)
  - reports/model_metrics.json
  - reports/paper_trade_metrics.json
  - reports/battery_daily_pnl.parquet
  - reports/live_metrics.json (optional)
  - reports/retrain_history.json (optional)

Writes:
  - docs/index.html (served directly by free GitHub Pages)
  - reports/dashboard.html (local convenience copy)

Usage:
  python src/build_dashboard.py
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
BATT_RTE = 0.85
BATT_HRS = 4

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


def build_dashboard(reports_dir: Path = REPORTS_DIR, docs_dir: Path = DOCS_DIR) -> Path:
    mm = json.loads((reports_dir / "model_metrics.json").read_text())
    pm = json.loads((reports_dir / "paper_trade_metrics.json").read_text())
    batt = pd.read_parquet(reports_dir / "battery_daily_pnl.parquet")

    live_path = reports_dir / "live_metrics.json"
    lm = json.loads(live_path.read_text()) if live_path.exists() else {}

    retrain_path = reports_dir / "retrain_history.json"
    rh = json.loads(retrain_path.read_text()) if retrain_path.exists() else []

    ledger_sum_path = reports_dir / "live_paper_summary.json"
    lps = json.loads(ledger_sum_path.read_text()) if ledger_sum_path.exists() else {}
    ledger_csv_path = reports_dir / "live_paper_ledger.csv"
    ledger_df = pd.read_csv(ledger_csv_path).tail(14) if ledger_csv_path.exists() else pd.DataFrame()

    # Load per-hour forecast + actual DA LMP for expandable day detail drawers
    log_path = reports_dir / "daily_forecast_log.parquet"
    da_path = Path("data/raw/miso/da_hourly_lmp.parquet")
    hourly_detail: dict[str, pd.DataFrame] = {}
    if log_path.exists():
        ldf = pd.read_parquet(log_path)
        if not ldf.empty:
            ldf["interval_start_utc"] = pd.to_datetime(ldf["interval_start_utc"], utc=True)
            ldf["_has_pred"] = ldf["comp_resid_p50"].notna().astype(int)
            ldf = ldf.sort_values(["interval_start_utc", "_has_pred", "before_cutoff", "issued_at_utc"])
            ldf = ldf.drop_duplicates(subset=["interval_start_utc"], keep="last").drop(columns=["_has_pred"])
            if da_path.exists():
                da_df = pd.read_parquet(da_path)
                da_df["interval_start_utc"] = pd.to_datetime(da_df["Interval Start"], utc=True)
                da_df = da_df[["interval_start_utc", "LMP"]].rename(columns={"LMP": "actual_da"}).drop_duplicates("interval_start_utc", keep="last")
                ldf = ldf.merge(da_df, on="interval_start_utc", how="left")
            else:
                ldf["actual_da"] = np.nan
            for op_d, grp in ldf.groupby("operating_date"):
                hourly_detail[str(op_d)] = grp.sort_values("est_he").copy()

    latest_csv = _latest_forecast_csv(reports_dir)
    fc = pd.read_csv(latest_csv) if latest_csv else pd.DataFrame()

    # Determine suggested charge/discharge hours on latest forecast
    chg_hrs: list[int] = []
    dis_hrs: list[int] = []
    op_day_label = "N/A"
    fc_mean = fc_min = fc_max = 0.0
    if not fc.empty:
        op_day_label = str(fc["operating_date"].iloc[0])
        fc_mean = float(fc["comp_resid_p50"].mean())
        fc_min = float(fc["comp_resid_p50"].min())
        fc_max = float(fc["comp_resid_p50"].max())
        order = np.argsort(fc["comp_resid_p50"].to_numpy(dtype=float))
        chg_hrs = sorted(fc.iloc[order[:BATT_HRS]]["est_he"].astype(int).tolist())
        dis_hrs = sorted(fc.iloc[order[-BATT_HRS:]]["est_he"].astype(int).tolist())

    # Chart 1: Latest 24h forecast curve
    fig_fc = go.Figure()
    if not fc.empty:
        x = fc["est_he"]
        fig_fc.add_trace(
            go.Scatter(
                x=x,
                y=fc["comp_resid_p90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=x,
                y=fc["comp_resid_p10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(59, 130, 246, 0.22)",
                name="comp_resid P10–P90",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=x,
                y=fc["comp_resid_p50"],
                mode="lines+markers",
                line=dict(color="#2563eb", width=2.5),
                name="comp_resid P50",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=x,
                y=fc["direct_resid_p50"],
                mode="lines",
                line=dict(color="#10b981", width=1.8, dash="dash"),
                name="direct_resid P50",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=x,
                y=fc["da_lmp_lag_24h"],
                mode="lines",
                line=dict(color="#94a3b8", width=1.5, dash="dot"),
                name="Prior Day Actual (D-1)",
            )
        )
        for h in chg_hrs:
            fig_fc.add_vrect(x0=h - 0.45, x1=h + 0.45, fillcolor="rgba(16, 185, 129, 0.14)", line_width=0)
        for h in dis_hrs:
            fig_fc.add_vrect(x0=h - 0.45, x1=h + 0.45, fillcolor="rgba(239, 68, 68, 0.14)", line_width=0)

    fig_fc.update_layout(
        xaxis_title="Hour Ending (Fixed EST)",
        yaxis_title="$/MWh",
        template="plotly_dark",
        height=390,
        margin=dict(l=55, r=20, t=20, b=85),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )

    # Chart 2: Component breakdown (MEC / MCC / MLC)
    fig_comp = go.Figure()
    if not fc.empty:
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mec_p50"], name="Energy (MEC)", marker_color="#3b82f6"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mcc_p50"], name="Congestion (MCC)", marker_color="#f59e0b"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mlc_p50"], name="Loss (MLC)", marker_color="#a855f7"))
    fig_comp.update_layout(
        xaxis_title="Hour Ending (Fixed EST)",
        yaxis_title="$/MWh",
        barmode="relative",
        template="plotly_dark",
        height=330,
        margin=dict(l=55, r=20, t=20, b=80),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
    )

    # Chart 3: Virtual Battery Cumulative P&L
    fig_batt = go.Figure()
    dt_b = pd.to_datetime(batt["operating_date"])
    for pol, lbl, color in [
        ("perfect_hindsight", "Perfect Hindsight (Oracle)", "#94a3b8"),
        ("model_comp_resid", "Model Dispatch (comp_resid)", "#3b82f6"),
        ("fixed_heuristic", "Fixed Heuristic (HE 2–5 / 18–21)", "#f59e0b"),
        ("naive_d1_dispatch", "Naive D-1 Dispatch", "#ef4444"),
    ]:
        fig_batt.add_trace(
            go.Scatter(
                x=dt_b,
                y=batt[pol].cumsum() / 1e6,
                mode="lines",
                name=lbl,
                line=dict(color=color, width=2.4 if "comp_resid" in pol or "perfect" in pol else 1.5),
            )
        )
    fig_batt.update_layout(
        xaxis_title="Operating Date",
        yaxis_title="Cumulative P&L ($M)",
        template="plotly_dark",
        height=370,
        margin=dict(l=55, r=20, t=20, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )

    # Chart 4: Seasonal Walk-Forward MAE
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
        yaxis_title="MAE ($/MWh)",
        barmode="group",
        template="plotly_dark",
        height=330,
        margin=dict(l=55, r=20, t=20, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
    )

    comp_m = mm["overall"]["comp_resid"]
    dir_m = mm["overall"]["direct_resid"]
    bm_comp = pm["virtual_battery"]["model_comp_resid"]
    drift = bool(lm.get("drift_alert", False))
    drift_msg = lm.get("drift_message", "Live track record initializing.")
    banner_bg = "#7f1d1d" if drift else "#064e3b"
    banner_border = "#ef4444" if drift else "#10b981"
    import ast

    ledger_rows_html = ""
    if ledger_df.empty:
        ledger_rows_html = "<tr><td colspan='5'>No logged days yet.</td></tr>"
    else:
        row_parts: list[str] = []
        for idx, (_, r) in enumerate(ledger_df.iloc[::-1].iterrows()):
            op_d = str(r["operating_date"])
            ab = r["actual_batt_pnl"]
            hp = r["heuristic_pnl"]
            op_p = r["oracle_pnl"]
            ep = r["exp_batt_pnl"]
            cls = "pos" if pd.notna(ab) and ab >= 0 else ("neg" if pd.notna(ab) else "")
            ab_str = f"${ab:,.0f}" if pd.notna(ab) else "Pending"
            badge = "Settled" if r["status"] == "settled" else "Pending"

            chg_list = ast.literal_eval(str(r["chg_he"])) if pd.notna(r["chg_he"]) else []
            dis_list = ast.literal_eval(str(r["dis_he"])) if pd.notna(r["dis_he"]) else []
            inc_list = ast.literal_eval(str(r["qband_inc_he"])) if pd.notna(r["qband_inc_he"]) else []
            dec_list = ast.literal_eval(str(r["qband_dec_he"])) if pd.notna(r["qband_dec_he"]) else []

            buy_lines: list[str] = []
            sell_lines: list[str] = []
            buy_cost_act = sell_rev_act = 0.0
            buy_cost_exp = sell_rev_exp = 0.0
            has_act = False

            hdf = hourly_detail.get(op_d)
            if hdf is not None:
                hmap = {int(hr["est_he"]): hr for _, hr in hdf.iterrows()}
                for h in chg_list:
                    hr = hmap.get(h)
                    if hr is None:
                        continue
                    fp = float(hr["comp_resid_p50"])
                    ap = hr["actual_da"]
                    buy_cost_exp += 100.0 * fp
                    ct_lbl = str(hr["interval_start_ct"]).replace(" CST", "").replace(" CDT", "")[-5:]
                    if pd.notna(ap):
                        has_act = True
                        buy_cost_act += 100.0 * float(ap)
                        buy_lines.append(f"<li>HE {h} ({ct_lbl} CT): forecast ${fp:.2f} → actual <b>${float(ap):.2f}</b>/MWh</li>")
                    else:
                        buy_lines.append(f"<li>HE {h} ({ct_lbl} CT): forecast <b>${fp:.2f}</b>/MWh</li>")

                for h in dis_list:
                    hr = hmap.get(h)
                    if hr is None:
                        continue
                    fp = float(hr["comp_resid_p50"])
                    ap = hr["actual_da"]
                    sell_rev_exp += 100.0 * BATT_RTE * fp
                    ct_lbl = str(hr["interval_start_ct"]).replace(" CST", "").replace(" CDT", "")[-5:]
                    if pd.notna(ap):
                        has_act = True
                        sell_rev_act += 100.0 * BATT_RTE * float(ap)
                        sell_lines.append(f"<li>HE {h} ({ct_lbl} CT): forecast ${fp:.2f} → actual <b>${float(ap):.2f}</b>/MWh</li>")
                    else:
                        sell_lines.append(f"<li>HE {h} ({ct_lbl} CT): forecast <b>${fp:.2f}</b>/MWh</li>")

            cost_summary = f"Actual cost: <b>${buy_cost_act:,.0f}</b>" if has_act else f"Est. cost: <b>${buy_cost_exp:,.0f}</b>"
            rev_summary = f"Actual rev: <b>${sell_rev_act:,.0f}</b>" if has_act else f"Est. rev: <b>${sell_rev_exp:,.0f}</b>"
            comp_str = ""
            if pd.notna(hp) and pd.notna(op_p):
                comp_str = f" · vs. Fixed Hours: ${hp:,.0f} · Best Possible: ${op_p:,.0f}"
            inc_str = f"HE {inc_list}" if inc_list else "None"
            dec_str = f"HE {dec_list}" if dec_list else "None"
            qb_pnl = r.get("qband_pnl")
            qb_str = f" (${qb_pnl:,.0f})" if pd.notna(qb_pnl) else ""

            row_parts.append(
                f"<tr class='ledger-row' onclick='toggleDetail({idx})'>"
                f"<td><b>{op_d}</b></td>"
                f"<td>{badge}</td>"
                f"<td>${ep:,.0f}</td>"
                f"<td class='{cls}'>{ab_str}</td>"
                f"<td><span class='btn-link' id='lbl-{idx}'>View trades ▾</span></td>"
                f"</tr>"
                f"<tr class='detail-row' id='det-{idx}'>"
                f"<td colspan='5'><div class='detail-box'>"
                f"<div style='font-size:0.86rem; color:#e2e8f0;'>"
                f"<b>Virtual Battery (100 MW / 400 MWh, 85% efficiency)</b>{comp_str}"
                f"</div>"
                f"<div class='detail-grid'>"
                f"<div><div class='detail-title'><span class='tag-buy'>BUY (Charge 400 MWh)</span> · {cost_summary}</div>"
                f"<ul style='margin:0; padding-left:18px; font-size:0.83rem; line-height:1.55;'>{''.join(buy_lines) or '<li>No charge hours</li>'}</ul></div>"
                f"<div><div class='detail-title'><span class='tag-sell'>SELL (Discharge 340 MWh)</span> · {rev_summary}</div>"
                f"<ul style='margin:0; padding-left:18px; font-size:0.83rem; line-height:1.55;'>{''.join(sell_lines) or '<li>No discharge hours</li>'}</ul></div>"
                f"</div>"
                f"<div style='margin-top:10px; font-size:0.82rem; color:#94a3b8;'>"
                f"<b>Optional DA vs. RT Spread (10 MW):</b> Sell DA / Buy RT: {inc_str} · Buy DA / Sell RT: {dec_str}{qb_str}"
                f"</div>"
                f"</div></td></tr>"
            )
        ledger_rows_html = "".join(row_parts)

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    last_retrain = rh[-1]["timestamp_utc"][:10] if rh else "Initial Phase 3 fit"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MISO MINN.HUB Day-Ahead Power Forecast</title>
  <style>
    body {{
      margin: 0; padding: 24px;
      background: #0f172a; color: #e2e8f0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; margin-bottom: 16px; }}
    h1 {{ margin: 0; font-size: 1.55rem; color: #f8fafc; }}
    .meta {{ color: #94a3b8; font-size: 0.88rem; }}
    .banner {{
      padding: 10px 14px; border-radius: 8px; margin-bottom: 18px;
      background: {banner_bg}; border: 1px solid {banner_border}; font-size: 0.9rem;
    }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .kpi {{
      background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px;
    }}
    .kpi .label {{ font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
    .kpi .sub {{ font-size: 0.8rem; color: #94a3b8; margin-top: 3px; }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 10px;
      padding: 14px; margin-bottom: 16px;
      min-width: 0; overflow: hidden;
    }}
    .card .plotly-graph-div, .card .js-plotly-plot {{ width: 100% !important; }}
    .card h3 {{
      margin: 0 0 8px 0; font-size: 1rem; font-weight: 600; color: #f8fafc;
    }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; min-width: 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }}
    th {{ color: #94a3b8; font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    .pos {{ color: #34d399; font-weight: 600; }}
    .neg {{ color: #f87171; font-weight: 600; }}
    .ledger-row {{ cursor: pointer; transition: background 0.15s ease; }}
    .ledger-row:hover {{ background: rgba(59, 130, 246, 0.12); }}
    .detail-row {{ display: none; background: #0f172a; }}
    .detail-row.open {{ display: table-row; }}
    .detail-box {{ padding: 12px 14px; border-left: 3px solid #3b82f6; }}
    .detail-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-top: 8px; }}
    .detail-title {{ font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 6px; }}
    .tag-buy {{ color: #34d399; font-weight: 600; }}
    .tag-sell {{ color: #f87171; font-weight: 600; }}
    .btn-link {{ color: #60a5fa; font-size: 0.82rem; text-decoration: underline; }}
    .scroll-x {{ overflow-x: auto; }}
    footer {{ color: #64748b; font-size: 0.8rem; text-align: center; margin-top: 20px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>MISO MINN.HUB — Day-Ahead Power Forecast &amp; Paper Trading</h1>
      <div class="meta">Updated {updated_utc} · Last model check: {last_retrain}</div>
    </header>
    <div class="banner">{drift_msg}</div>
    <div class="kpis">
      <div class="kpi">
        <div class="label">Latest Forecast ({op_day_label})</div>
        <div class="value">${fc_mean:.2f}/MWh</div>
        <div class="sub">Range ${fc_min:.2f} – ${fc_max:.2f} (P50)</div>
      </div>
      <div class="kpi">
        <div class="label">Battery Dispatch (HE EST)</div>
        <div class="value">Chg {chg_hrs}</div>
        <div class="sub">Dis {dis_hrs}</div>
      </div>
      <div class="kpi">
        <div class="label">OOF MAE (comp / direct)</div>
        <div class="value">${comp_m['mae']:.2f} / ${dir_m['mae']:.2f}</div>
        <div class="sub">80% Cov: {comp_m['coverage_80']*100:.1f}% · SpikeRec: {comp_m['spike_recall']*100:.1f}%</div>
      </div>
      <div class="kpi">
        <div class="label">Battery Oracle Capture</div>
        <div class="value">{bm_comp['capture_pct']:.1f}%</div>
        <div class="sub">${bm_comp['total_pnl']:,.0f} (${bm_comp['usd_per_kw_month']:.2f}/kW-mo)</div>
      </div>
      <div class="kpi">
        <div class="label">Live Track Record</div>
        <div class="value">{lm.get('scored_days', 0)} days</div>
        <div class="sub">Live MAE: {f"${lm['live_mae']:.2f}" if lm.get('live_mae') is not None else "Pending"}</div>
      </div>
    </div>
    <div class="card">
      <h3>MINN.HUB DA LMP 24-Hour Forecast — Operating Day {op_day_label} (Green = Charge, Red = Discharge)</h3>
      {_fig_html(fig_fc, include_plotlyjs="cdn")}
    </div>
    <div class="card">
      <h3>Predicted LMP Components (MEC + MCC + MLC)</h3>
      {_fig_html(fig_comp)}
    </div>
    <div class="card">
      <h3>Walk-Forward Out-of-Sample MAE by Season ($/MWh)</h3>
      {_fig_html(fig_seas)}
    </div>
    <div class="card">
      <h3>Virtual Battery Cumulative P&amp;L (100 MW / 400 MWh, 85% RTE, DA Settlement)</h3>
      {_fig_html(fig_batt)}
    </div>
    <div class="card">
      <h3>Paper-Trade Profit &amp; Loss (Click any day for buy/sell details)</h3>
      <div class="meta" style="margin-bottom: 10px;">
        Settled: {lps.get('settled_days', 0)} days · Pending: {lps.get('pending_days', 0)} ·
        Total Live P&amp;L: <b>${lps.get('total_battery_pnl', 0.0):,.0f}</b>
        (vs. Fixed Hours ${lps.get('total_heuristic_pnl', 0.0):,.0f}) ·
        Best-Possible Capture: {f"{lps['oracle_capture_pct']:.1f}%" if lps.get('oracle_capture_pct') is not None else "Pending"}
      </div>
      <div class="scroll-x">
        <table>
          <thead>
            <tr>
              <th>Date</th><th>Status</th><th>Expected P&amp;L</th><th>Actual P&amp;L</th><th>Details</th>
            </tr>
          </thead>
          <tbody>
            {ledger_rows_html}
          </tbody>
        </table>
      </div>
    </div>
    <footer>Paper trading only · Public MISO &amp; Open-Meteo data · Automated via GitHub Actions &amp; GitHub Pages</footer>
  </div>
  <script>
    function toggleDetail(idx) {{
      const row = document.getElementById('det-' + idx);
      const lbl = document.getElementById('lbl-' + idx);
      if (!row) return;
      const open = row.classList.toggle('open');
      if (lbl) lbl.textContent = open ? 'Hide trades ▴' : 'View trades ▾';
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

    rep_out = reports_dir / "dashboard.html"
    rep_out.write_text(html)
    logger.info("Built dashboard -> %s (copy: %s)", docs_out, rep_out)
    return docs_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_dashboard()
