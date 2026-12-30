"""Build the standalone Client Desk page `docs/client.html`.

Simulates a realistic Upper Midwest power-generation client (heavy Coal & Natural Gas,
growing into Wind & Solar) selling into MISO `MINN.HUB`. Strictly read-only on existing
data files — never touches or modifies any frozen DA virtual trading model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
REPORTS_DIR = Path("reports")
DOCS_DIR = Path("docs")


def _latest_by_interval(df: pd.DataFrame, ts_col: str = "Interval Start") -> pd.DataFrame:
    out = df.copy()
    out["ts"] = pd.to_datetime(out[ts_col], utc=True, errors="coerce")
    out = out.dropna(subset=["ts"])
    if "Publish Time" in out.columns:
        out["pub"] = pd.to_datetime(out["Publish Time"], utc=True, errors="coerce")
        out = out.sort_values(["ts", "pub"]).drop_duplicates(subset=["ts"], keep="last")
    else:
        out = out.drop_duplicates(subset=["ts"], keep="last")
    return out.sort_values("ts")


def _load_client_payload(data_dir: Path = DATA_DIR, reports_dir: Path = REPORTS_DIR) -> dict:
    da = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/da_hourly_lmp.parquet"))
    rt = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/rt_hourly_lmp.parquet"))
    wf = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/wind_forecast.parquet"))
    sf = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/solar_forecast.parquet"))

    # Normalize North wind/solar into 0..1 capacity factors using 99th pct cap
    wf_max = max(float(wf["North"].quantile(0.99)), 1.0)
    sf_max = max(float(sf["North"].quantile(0.99)), 1.0)
    wf["wind_cf"] = np.clip(wf["North"].astype(float) / wf_max, 0.0, 1.0)
    sf["solar_cf"] = np.clip(sf["North"].astype(float) / sf_max, 0.0, 1.0)

    df = (
        da[["ts", "LMP"]].rename(columns={"LMP": "da"})
        .merge(rt[["ts", "LMP"]].rename(columns={"LMP": "rt"}), on="ts", how="left")
        .merge(wf[["ts", "wind_cf", "North"]].rename(columns={"North": "wind_mw_miso"}), on="ts", how="left")
        .merge(sf[["ts", "solar_cf", "North"]].rename(columns={"North": "solar_mw_miso"}), on="ts", how="left")
    )
    df["wind_cf"] = df["wind_cf"].fillna(0.0)
    df["solar_cf"] = df["solar_cf"].fillna(0.0)
    df["ct"] = df["ts"].dt.tz_convert("America/Chicago")
    df["d"] = df["ct"].dt.strftime("%Y-%m-%d")
    df["hr"] = df["ct"].dt.hour

    # Latest Henry Hub gas & frozen Ensemble signals (read-only)
    hh_gas = 2.70
    cl_path = reports_dir / "challenger_log.parquet"
    ens_cols = pd.DataFrame(columns=["ts", "ens_p50", "ens_spike"])
    if cl_path.exists():
        cl = pd.read_parquet(cl_path)
        if "hh_gas_price" in cl.columns and cl["hh_gas_price"].notna().any():
            hh_gas = float(cl["hh_gas_price"].dropna().iloc[-1])
        cl["ts"] = pd.to_datetime(cl["interval_start_utc"], utc=True, errors="coerce")
        ens_cols = cl[["ts", "ens_spread_p50", "ens_spike_prob"]].rename(
            columns={"ens_spread_p50": "ens_p50", "ens_spike_prob": "ens_spike"}
        ).drop_duplicates(subset=["ts"], keep="last")

    # Also pull historical OOS ensemble predictions if present for 90-day Model-Guided mode
    oof_path = reports_dir / "spread_oof_ens.parquet"
    if oof_path.exists():
        oof = pd.read_parquet(oof_path)
        if "interval_start_utc" in oof.columns:
            oof["ts"] = pd.to_datetime(oof["interval_start_utc"], utc=True, errors="coerce")
            oof_sub = oof[["ts", "spread_p50", "spike_prob"]].rename(
                columns={"spread_p50": "oof_p50", "spike_prob": "oof_spike"}
            ).drop_duplicates(subset=["ts"], keep="last")
            df = df.merge(oof_sub, on="ts", how="left")
        else:
            df["oof_p50"] = np.nan
            df["oof_spike"] = np.nan
    else:
        df["oof_p50"] = np.nan
        df["oof_spike"] = np.nan

    df = df.merge(ens_cols, on="ts", how="left")
    df["p50"] = df["ens_p50"].fillna(df["oof_p50"]).fillna(0.0)
    df["spike"] = df["ens_spike"].fillna(df["oof_spike"]).fillna(0.0)

    # Settled window: last 90 days of complete RT settlement
    settled = df[df["rt"].notna()].copy()
    if len(settled) > 0:
        dates_90 = sorted(settled["d"].unique())[-90:]
        settled = settled[settled["d"].isin(dates_90)].copy()

    # Latest day for intraday / next-day dispatch monitor (prefers latest pending DA day)
    latest_date = sorted(df["d"].unique())[-1] if len(df) else ""
    next_day = df[df["d"] == latest_date].sort_values("hr").copy()

    rows = [
        [
            r.d,
            int(r.hr),
            round(float(r.da), 2),
            round(float(r.rt), 2),
            round(float(r.wind_cf), 3),
            round(float(r.solar_cf), 3),
            round(float(r.p50), 2),
            round(float(r.spike), 3),
        ]
        for r in settled.itertuples(index=False)
    ]

    next_rows = [
        [
            r.d,
            int(r.hr),
            round(float(r.da), 2),
            None if pd.isna(r.rt) else round(float(r.rt), 2),
            round(float(r.wind_cf), 3),
            round(float(r.solar_cf), 3),
            round(float(r.p50), 2),
            round(float(r.spike), 3),
        ]
        for r in next_day.itertuples(index=False)
    ]

    live_start = "2026-12-23"
    return {
        "hh_gas": round(hh_gas, 2),
        "live_start": live_start,
        "latest_date": latest_date,
        "settled_cols": ["d", "hr", "da", "rt", "wcf", "scf", "p50", "spike"],
        "rows": rows,
        "next_rows": next_rows,
    }


def build_client_page(
    data_dir: Path = DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    docs_dir: Path = DOCS_DIR,
) -> Path:
    payload = _load_client_payload(data_dir=data_dir, reports_dir=reports_dir)
    payload_json = json.dumps(payload, separators=(",", ":"))
    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    hh_gas = payload["hh_gas"]
    latest_date = payload["latest_date"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Client Desk — Multi-Asset Power Portfolio Simulator</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: #0c0e14; color: #e5e7eb;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13px; line-height: 1.5;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 14px 18px 40px; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
      gap: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 8px; margin-bottom: 10px;
    }}
    h1 {{ font-size: 1.12rem; margin: 0; font-weight: 700; color: #f3f4f6; }}
    h2 {{ font-size: 0.9rem; margin: 0 0 8px; font-weight: 600; color: #f3f4f6; }}
    .meta {{ color: #788296; font-size: 0.75rem; }}
    .nav-strip {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
      padding: 6px 12px; margin-bottom: 12px; background: #111520;
      border: 1px solid #1e2430; border-radius: 4px; font-size: 0.74rem;
    }}
    .nav-strip a {{ color: #9ca3af; text-decoration: none; padding: 2px 7px; border-radius: 3px; font-weight: 500; }}
    .nav-strip a:hover {{ color: #f3f4f6; background: #1a2130; }}
    .nav-strip a.active {{ color: #fbbf24; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); font-weight: 600; }}
    .intro {{
      background: linear-gradient(135deg, #131926 0%, #10141f 100%);
      border: 1px solid #243044; border-left: 3px solid #10b981;
      border-radius: 4px; padding: 13px 16px; margin-bottom: 12px; font-size: 0.82rem; color: #cbd5e1;
    }}
    .intro b {{ color: #f3f4f6; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px;
      padding: 13px 15px; margin-bottom: 12px;
    }}
    .ctrl-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px; margin-top: 8px;
    }}
    .ctrl label {{
      display: flex; justify-content: space-between; font-size: 0.75rem; color: #cbd5e1; margin-bottom: 4px;
    }}
    .ctrl input[type=range] {{ width: 100%; accent-color: #f59e0b; }}
    .ctrl select {{
      width: 100%; background: #0f131c; color: #e5e7eb; border: 1px solid #2a3448;
      border-radius: 3px; padding: 5px 8px; font-size: 0.78rem;
    }}
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }}
    .win-btn {{
      background: #0f131c; color: #9ca3af; border: 1px solid #2a3448; border-radius: 3px;
      padding: 4px 10px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; cursor: pointer;
    }}
    .win-btn.active {{ color: #fbbf24; border-color: #f59e0b; background: rgba(245,158,11,0.12); }}
    .kpis {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px;
    }}
    @media (max-width: 820px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 480px) {{ .kpis {{ grid-template-columns: 1fr; }} }}
    .kpi {{ background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 11px 13px; }}
    .kpi .lbl {{ font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.05em; color: #788296; }}
    .kpi .val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 600; color: #f3f4f6; margin-top: 2px; }}
    .kpi .sub {{ font-size: 0.7rem; color: #8590a6; margin-top: 2px; }}
    .pos {{ color: #34d399 !important; }}
    .neg {{ color: #f87171 !important; }}
    .scroll-x {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; }}
    th, td {{ text-align: right; padding: 6px 9px; border-bottom: 1px solid #1a202e; white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #788296; font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .tag {{
      display: inline-block; padding: 1px 6px; border-radius: 3px;
      font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; font-weight: 600;
    }}
    .t-run {{ color: #34d399; background: rgba(16,185,129,0.12); }}
    .t-curt {{ color: #f87171; background: rgba(239,68,68,0.12); }}
    .t-hedge {{ color: #fbbf24; background: rgba(245,158,11,0.12); }}
    .t-idle {{ color: #9ca3af; background: rgba(156,163,175,0.12); }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Client Desk — Multi-Asset Power Generation Portfolio</h1>
        <div class="meta">Simulated paper portfolio · Heavy Coal &amp; Natural Gas + growing Wind &amp; Solar · MISO <code>MINN.HUB</code> (read-only on live market data)</div>
      </div>
      <div class="meta mono">UPD {updated_utc} · HH GAS ${hh_gas:.2f}</div>
    </header>

    <div class="nav-strip mono">
      <a href="./overview.html">Overview</a>
      <a href="./index.html">Live Cockpit</a>
      <a class="active" href="./client.html">Client Desk</a>
      <a href="./champion.html">Champion (97)</a>
      <a href="./research.html">Research Lab</a>
      <a href="./models.html">Model Guide &amp; Math</a>
      <a href="./learn.html">Study Guide</a>
    </div>

    <div class="intro">
      <b>What this simulates:</b> A regional Midwest power producer—mostly <b>coal &amp; natural gas</b>, with a newer starter fleet of <b>wind &amp; solar</b>—deciding every morning how much power to lock in at Day-Ahead prices vs. let ride in Real-Time, and when to turn units down instead of losing money. It compares your settings straight against a <b>&ldquo;Do Nothing&rdquo; benchmark</b> (running 100% into Real-Time with zero hedging or economic shut-offs). <i>Frozen DA virtual models are untouched.</i>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2 style="margin:0;">Client Fleet &amp; Risk Controls</h2>
        <div class="btn-row">
          <button class="win-btn active" data-win="live" onclick="setWin('live', this)">Live Window (Dec 23+)</button>
          <button class="win-btn" data-win="30" onclick="setWin('30', this)">Last 30 Days</button>
          <button class="win-btn" data-win="90" onclick="setWin('90', this)">Last 90 Days</button>
        </div>
      </div>
      <div class="ctrl-grid">
        <div class="ctrl">
          <label><span>Coal Capacity</span><span class="mono" id="lbl-coal">200 MW</span></label>
          <input type="range" id="in-coal" min="0" max="400" step="10" value="200" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Natural Gas Capacity</span><span class="mono" id="lbl-gas">200 MW</span></label>
          <input type="range" id="in-gas" min="0" max="400" step="10" value="200" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Wind Capacity</span><span class="mono" id="lbl-wind">70 MW</span></label>
          <input type="range" id="in-wind" min="0" max="250" step="10" value="70" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Solar Capacity</span><span class="mono" id="lbl-solar">30 MW</span></label>
          <input type="range" id="in-solar" min="0" max="150" step="10" value="30" oninput="renderAll()" />
        </div>
      </div>
      <div class="ctrl-grid" style="margin-top:10px; padding-top:10px; border-top:1px solid #1e2430;">
        <div class="ctrl">
          <label><span>Hedge Strategy (DA Lock-In)</span><span class="mono" id="lbl-mix">500 MW total</span></label>
          <select id="in-strat" onchange="renderAll()">
            <option value="model">Model-Guided (uses Ensemble signal)</option>
            <option value="balanced" selected>Balanced (65% locked in DA)</option>
            <option value="conservative">Conservative (85% locked in DA)</option>
            <option value="aggressive">Merchant / Aggressive (35% DA)</option>
          </select>
        </div>
        <div class="ctrl">
          <label><span>Coal Operating Cost</span><span class="mono" id="lbl-ccost">$28/MWh</span></label>
          <input type="range" id="in-ccost" min="18" max="50" step="1" value="28" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Gas Cost (Heat Rate &times; ${hh_gas:.2f} + $3.50)</span><span class="mono" id="lbl-gcost">$23.75/MWh</span></label>
          <input type="range" id="in-hr" min="6.5" max="11.0" step="0.5" value="7.5" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Wind / Solar Shut-Off Floor</span><span class="mono" id="lbl-floor">$0/MWh</span></label>
          <select id="in-floor" onchange="renderAll()">
            <option value="0" selected>$0/MWh (stop if prices turn negative)</option>
            <option value="-25">&minus;$25/MWh (tax credit keeps it running)</option>
          </select>
        </div>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Portfolio Net Margin</div>
        <div class="val" id="k-margin">$0</div>
        <div class="sub" id="k-days">Revenue minus fuel &amp; variable costs</div>
      </div>
      <div class="kpi">
        <div class="lbl">vs. &ldquo;Do Nothing&rdquo; Benchmark</div>
        <div class="val" id="k-uplift">$0</div>
        <div class="sub" id="k-bench">100% Real-Time, no shut-offs</div>
      </div>
      <div class="kpi">
        <div class="lbl">Worst Single Day</div>
        <div class="val" id="k-worst">$0</div>
        <div class="sub" id="k-worst-sub">vs. Do Nothing worst day</div>
      </div>
      <div class="kpi">
        <div class="lbl">Negative / Unprofitable Hours Avoided</div>
        <div class="val" id="k-avoid">0 hrs</div>
        <div class="sub" id="k-hedge-sub">Avg DA hedge: 65%</div>
      </div>
    </div>

    <div class="card">
      <h2>Daily Net Margin: Your Strategy vs. &ldquo;Do Nothing&rdquo; (100% Real-Time)</h2>
      <div id="chart-daily" style="width:100%; height:295px;"></div>
      <div class="meta" style="margin-top:6px;">
        Shows profit after fuel/variable costs each day. Economic dispatch turns coal/gas down whenever market price sits below operating cost, and curtails wind/solar below the selected floor.
      </div>
    </div>

    <div class="card">
      <h2>Asset-by-Asset Scorecard</h2>
      <div class="scroll-x">
        <table>
          <thead>
            <tr>
              <th>Asset</th>
              <th>Capacity</th>
              <th>Share</th>
              <th>Operating Cost</th>
              <th>Generation (MWh)</th>
              <th>Gross Revenue</th>
              <th>Fuel / Ops Cost</th>
              <th>Net Margin</th>
              <th>Hours Running</th>
            </tr>
          </thead>
          <tbody id="asset-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Intraday / Next-Day Dispatch &amp; Price Alerts ({latest_date})</h2>
      <div class="meta" style="margin-bottom:8px;">
        Uses the latest cleared Day-Ahead prices, MISO North wind/solar curve, and frozen <code>Ensemble</code> signal to flag run, hedge, and curtailment hours.
      </div>
      <div class="scroll-x">
        <table>
          <thead>
            <tr>
              <th>Hour (CT)</th>
              <th>DA Price</th>
              <th>RT Price</th>
              <th>Wind %</th>
              <th>Solar %</th>
              <th>Ensemble Signal</th>
              <th>Suggested Action</th>
            </tr>
          </thead>
          <tbody id="alert-tbody"></tbody>
        </table>
      </div>
    </div>

    <footer>Client Desk · Read-only simulation using live MISO MINN.HUB prices, MISO North wind/solar curves &amp; Henry Hub gas · Paper simulation only</footer>
  </div>

  <script>
    const DATA = {payload_json};
    let activeWin = 'live';

    function fmtMoney(x, showPlus=false) {{
      const s = (x < 0 ? '−' : (showPlus && x > 0 ? '+' : '')) + '$' + Math.round(Math.abs(x)).toLocaleString();
      return s;
    }}

    function setWin(w, btn) {{
      activeWin = w;
      document.querySelectorAll('.win-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderAll();
    }}

    function hedgeFrac(strat, p50, spike) {{
      if (strat === 'conservative') return 0.85;
      if (strat === 'balanced') return 0.65;
      if (strat === 'aggressive') return 0.35;
      // Model-Guided: lean on frozen Ensemble DA-RT signal
      if (spike >= 0.15) return 0.80; // volatile tail -> lock more in DA
      if (p50 > 2.0) return 0.85;     // DA looks rich -> sell more DA
      if (p50 < -5.0) return 0.40;    // RT looks hot -> leave more open to RT
      return 0.65;
    }}

    function filterRows() {{
      const all = DATA.rows;
      if (!all.length) return [];
      const uniq = [...new Set(all.map(r => r[0]))].sort();
      let keepDates = uniq;
      if (activeWin === 'live') {{
        keepDates = uniq.filter(d => d >= DATA.live_start);
        if (!keepDates.length) keepDates = uniq.slice(-7);
      }} else {{
        const n = parseInt(activeWin, 10);
        keepDates = uniq.slice(-n);
      }}
      const s = new Set(keepDates);
      return all.filter(r => s.has(r[0]));
    }}

    function renderAll() {{
      const coalMW = parseFloat(document.getElementById('in-coal').value);
      const gasMW = parseFloat(document.getElementById('in-gas').value);
      const windMW = parseFloat(document.getElementById('in-wind').value);
      const solarMW = parseFloat(document.getElementById('in-solar').value);
      const totalMW = coalMW + gasMW + windMW + solarMW || 1;
      const coalCost = parseFloat(document.getElementById('in-ccost').value);
      const heatRate = parseFloat(document.getElementById('in-hr').value);
      const gasCost = heatRate * DATA.hh_gas + 3.50;
      const renFloor = parseFloat(document.getElementById('in-floor').value);
      const strat = document.getElementById('in-strat').value;

      document.getElementById('lbl-coal').textContent = coalMW + ' MW';
      document.getElementById('lbl-gas').textContent = gasMW + ' MW';
      document.getElementById('lbl-wind').textContent = windMW + ' MW';
      document.getElementById('lbl-solar').textContent = solarMW + ' MW';
      document.getElementById('lbl-mix').textContent = (coalMW+gasMW+windMW+solarMW) + ' MW total';
      document.getElementById('lbl-ccost').textContent = '$' + coalCost.toFixed(0) + '/MWh';
      document.getElementById('lbl-gcost').textContent = '$' + gasCost.toFixed(2) + '/MWh';
      document.getElementById('lbl-floor').textContent = (renFloor < 0 ? '−$' + Math.abs(renFloor) : '$' + renFloor) + '/MWh';

      const rows = filterRows();
      const dailyStrat = {{}};
      const dailyBench = {{}};
      let avoidedHrs = 0;
      let hedgeSum = 0;

      const stats = {{
        coal:  {{ cap: coalMW, cost: coalCost, mwh: 0, rev: 0, fcost: 0, hrs: 0 }},
        gas:   {{ cap: gasMW,  cost: gasCost,  mwh: 0, rev: 0, fcost: 0, hrs: 0 }},
        wind:  {{ cap: windMW, cost: 0,        mwh: 0, rev: 0, fcost: 0, hrs: 0 }},
        solar: {{ cap: solarMW,cost: 0,        mwh: 0, rev: 0, fcost: 0, hrs: 0 }},
      }};

      for (const r of rows) {{
        const [d, hr, da, rt, wcf, scf, p50, spike] = r;
        const h = hedgeFrac(strat, p50, spike);
        hedgeSum += h;
        const effPrice = h * da + (1 - h) * rt;

        // "Do Nothing" benchmark: 100% RT, units stay online regardless of price
        const bCoal = coalMW * (rt - coalCost);
        const bGas  = gasMW  * (rt - gasCost);
        const bWind = (windMW * wcf) * rt;
        const bSol  = (solarMW * scf) * rt;
        dailyBench[d] = (dailyBench[d] || 0) + bCoal + bGas + bWind + bSol;

        let sMargin = 0;
        let hrAvoided = false;

        // Economic dispatch: Coal & Gas run when blended expected price clears cost
        if (coalMW > 0 && effPrice >= coalCost) {{
          const rev = coalMW * effPrice, fc = coalMW * coalCost;
          stats.coal.mwh += coalMW; stats.coal.rev += rev; stats.coal.fcost += fc; stats.coal.hrs += 1;
          sMargin += (rev - fc);
        }} else if (coalMW > 0) {{ hrAvoided = true; }}

        if (gasMW > 0 && effPrice >= gasCost) {{
          const rev = gasMW * effPrice, fc = gasMW * gasCost;
          stats.gas.mwh += gasMW; stats.gas.rev += rev; stats.gas.fcost += fc; stats.gas.hrs += 1;
          sMargin += (rev - fc);
        }} else if (gasMW > 0) {{ hrAvoided = true; }}

        // Wind & Solar curtail if blended price falls below selected floor
        const wOut = windMW * wcf;
        if (wOut > 0 && effPrice >= renFloor) {{
          const rev = wOut * effPrice;
          stats.wind.mwh += wOut; stats.wind.rev += rev; stats.wind.hrs += 1;
          sMargin += rev;
        }} else if (wOut > 0) {{ hrAvoided = true; }}

        const sOut = solarMW * scf;
        if (sOut > 0 && effPrice >= renFloor) {{
          const rev = sOut * effPrice;
          stats.solar.mwh += sOut; stats.solar.rev += rev; stats.solar.hrs += 1;
          sMargin += rev;
        }} else if (sOut > 0) {{ hrAvoided = true; }}

        if (hrAvoided) avoidedHrs += 1;
        dailyStrat[d] = (dailyStrat[d] || 0) + sMargin;
      }}

      const dates = Object.keys(dailyStrat).sort();
      const sVals = dates.map(d => dailyStrat[d]);
      const bVals = dates.map(d => dailyBench[d]);
      const totStrat = sVals.reduce((a, b) => a + b, 0);
      const totBench = bVals.reduce((a, b) => a + b, 0);
      const uplift = totStrat - totBench;
      const worstS = sVals.length ? Math.min(...sVals) : 0;
      const worstB = bVals.length ? Math.min(...bVals) : 0;
      const avgHedge = rows.length ? Math.round((hedgeSum / rows.length) * 100) : 0;

      const km = document.getElementById('k-margin');
      km.textContent = fmtMoney(totStrat);
      km.className = 'val ' + (totStrat >= 0 ? 'pos' : 'neg');
      document.getElementById('k-days').textContent = dates.length + ' settled days · net after fuel';

      const ku = document.getElementById('k-uplift');
      ku.textContent = fmtMoney(uplift, true);
      ku.className = 'val ' + (uplift >= 0 ? 'pos' : 'neg');
      document.getElementById('k-bench').textContent = 'vs. ' + fmtMoney(totBench) + ' Do Nothing';

      const kw = document.getElementById('k-worst');
      kw.textContent = fmtMoney(worstS);
      kw.className = 'val ' + (worstS >= 0 ? 'pos' : 'neg');
      document.getElementById('k-worst-sub').textContent = 'Do Nothing worst: ' + fmtMoney(worstB);

      document.getElementById('k-avoid').textContent = avoidedHrs + ' hrs';
      document.getElementById('k-hedge-sub').textContent = 'Avg DA hedge: ' + avgHedge + '%';

      // Daily Margin Plotly Chart
      Plotly.newPlot('chart-daily', [
        {{
          x: dates, y: bVals, type: 'bar', name: 'Do Nothing (100% RT)',
          marker: {{ color: 'rgba(100,116,139,0.55)' }},
          hovertemplate: '%{{x}}<br>Do Nothing: $%{{y:,.0f}}<extra></extra>'
        }},
        {{
          x: dates, y: sVals, type: 'scatter', mode: 'lines+markers', name: 'Your Strategy',
          line: {{ color: '#10b981', width: 2.2 }}, marker: {{ size: 4 }},
          hovertemplate: '%{{x}}<br>Your Strategy: $%{{y:,.0f}}<extra></extra>'
        }}
      ], {{
        template: 'plotly_dark',
        paper_bgcolor: '#131722', plot_bgcolor: '#0d1118',
        margin: {{ l: 64, r: 16, t: 14, b: 46 }},
        legend: {{ orientation: 'h', y: -0.22, x: 0, font: {{ size: 10 }} }},
        xaxis: {{ gridcolor: '#1e2430' }},
        yaxis: {{ gridcolor: '#1e2430', title: 'Daily Net Margin ($)' }},
        hovermode: 'x unified',
      }}, {{ responsive: true, displayModeBar: false }});

      // Asset Table
      const defs = [
        ['Coal (Baseload)', 'coal'],
        ['Natural Gas (Peaker / CC)', 'gas'],
        ['Wind (MN North Curve)', 'wind'],
        ['Solar (MN North Curve)', 'solar'],
      ];
      let tbody = '';
      for (const [label, key] of defs) {{
        const st = stats[key];
        const net = st.rev - st.fcost;
        const share = Math.round((st.cap / totalMW) * 100);
        const costTxt = st.cost > 0 ? '$' + st.cost.toFixed(2) + '/MWh' : (renFloor < 0 ? 'PTC −$' + Math.abs(renFloor) : '$0/MWh');
        tbody += `<tr>
          <td><b>${{label}}</b></td>
          <td class="mono">${{st.cap}} MW</td>
          <td class="mono">${{share}}%</td>
          <td class="mono">${{costTxt}}</td>
          <td class="mono">${{Math.round(st.mwh).toLocaleString()}}</td>
          <td class="mono">${{fmtMoney(st.rev)}}</td>
          <td class="mono">${{fmtMoney(st.fcost)}}</td>
          <td class="mono ${{net >= 0 ? 'pos' : 'neg'}}">${{fmtMoney(net, true)}}</td>
          <td class="mono">${{st.hrs}} / ${{rows.length}}</td>
        </tr>`;
      }}
      document.getElementById('asset-tbody').innerHTML = tbody;

      // Latest Day Alert Table
      let atbody = '';
      for (const r of DATA.next_rows) {{
        const [d, hr, da, rt, wcf, scf, p50, spike] = r;
        const hh = String(hr).padStart(2, '0') + ':00';
        const rtTxt = rt === null ? 'Pending' : ('$' + rt.toFixed(2));
        let sig = 'Neutral', act = '<span class="tag t-run">Run Normal</span>';
        if (spike >= 0.15) {{
          sig = 'Spike ' + Math.round(spike * 100) + '%';
          act = '<span class="tag t-hedge">High Risk · Lock DA</span>';
        }} else if (da < renFloor) {{
          sig = 'Negative/Low';
          act = '<span class="tag t-curt">Curtail Wind/Solar</span>';
        }} else if (da < Math.min(coalCost, gasCost)) {{
          sig = 'Below Fuel Cost';
          act = '<span class="tag t-idle">Ramp Down Thermal</span>';
        }} else if (p50 > 2.0) {{
          sig = 'DA Rich (+$' + p50.toFixed(1) + ')';
          act = '<span class="tag t-hedge">Hedge More DA</span>';
        }} else if (p50 < -5.0) {{
          sig = 'RT Hot (−$' + Math.abs(p50).toFixed(1) + ')';
          act = '<span class="tag t-run">Hold More RT</span>';
        }}
        atbody += `<tr>
          <td class="mono">${{hh}}</td>
          <td class="mono">$${{da.toFixed(2)}}</td>
          <td class="mono">${{rtTxt}}</td>
          <td class="mono">${{Math.round(wcf * 100)}}%</td>
          <td class="mono">${{Math.round(scf * 100)}}%</td>
          <td class="mono" style="color:#9ca3af;">${{sig}}</td>
          <td>${{act}}</td>
        </tr>`;
      }}
      document.getElementById('alert-tbody').innerHTML = atbody;
    }}

    renderAll();
  </script>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "client.html"
    out.write_text(html)
    logger.info("Built Client Desk page (%d settled hrs) -> %s", len(payload["rows"]), out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_client_page()
