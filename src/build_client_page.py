"""Build the Client Desk page `docs/client.html` — 24/7 Real-Time Utility Balancing Simulator.

Models how a Midwest 24/7 Real-Time trading desk (e.g., serving co-ops/munis across MISO)
manages a mixed generation fleet (Coal, Natural Gas, Wind, Solar) against customer load:
  1. Start with the Day-Ahead plan (scheduled supply vs. expected load).
  2. Real-Time surprises hit: load shifts, wind/solar variance, optional plant derate.
  3. The RT desk reacts every hour: ramp Natural Gas first, then BUY/SELL the leftover
     imbalance in MISO Real-Time (or CURTAIL renewables if RT turns negative).

Strictly read-only on existing MISO data files; never touches any frozen DA model.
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


def _load_balancing_payload(data_dir: Path = DATA_DIR) -> dict:
    da = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/da_hourly_lmp.parquet"))
    rt = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/rt_hourly_lmp.parquet"))
    wf = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/wind_forecast.parquet"))
    sf = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/solar_forecast.parquet"))
    lf = _latest_by_interval(pd.read_parquet(data_dir / "raw/miso/load_forecast.parquet"))

    wf_max = max(float(wf["North"].quantile(0.99)), 1.0)
    sf_max = max(float(sf["North"].quantile(0.99)), 1.0)
    lcol = "LRZ1 MTLF" if "LRZ1 MTLF" in lf.columns else "MISO MTLF"
    lf_max = max(float(lf[lcol].quantile(0.99)), 1.0)

    wf["wcf"] = np.clip(wf["North"].astype(float) / wf_max, 0.0, 1.0)
    sf["scf"] = np.clip(sf["North"].astype(float) / sf_max, 0.0, 1.0)
    lf["lcf"] = np.clip(lf[lcol].astype(float) / lf_max, 0.4, 1.0)

    df = (
        da[["ts", "LMP"]].rename(columns={"LMP": "da"})
        .merge(rt[["ts", "LMP"]].rename(columns={"LMP": "rt"}), on="ts", how="left")
        .merge(wf[["ts", "wcf"]], on="ts", how="left")
        .merge(sf[["ts", "scf"]], on="ts", how="left")
        .merge(lf[["ts", "lcf"]], on="ts", how="left")
    )
    df["wcf"] = df["wcf"].fillna(0.0)
    df["scf"] = df["scf"].fillna(0.0)
    df["lcf"] = df["lcf"].fillna(0.75)
    df["ct"] = df["ts"].dt.tz_convert("America/Chicago")
    df["d"] = df["ct"].dt.strftime("%Y-%m-%d")
    df["hr"] = df["ct"].dt.hour

    settled = df[df["rt"].notna()].copy()
    dates_30 = sorted(settled["d"].unique())[-30:] if len(settled) else []
    settled = settled[settled["d"].isin(dates_30)].copy()
    latest_settled = dates_30[-1] if dates_30 else ""

    rows = [
        [
            r.d,
            int(r.hr),
            round(float(r.da), 2),
            round(float(r.rt), 2),
            round(float(r.wcf), 3),
            round(float(r.scf), 3),
            round(float(r.lcf), 3),
        ]
        for r in settled.itertuples(index=False)
    ]

    return {
        "live_start": "2026-12-23",
        "latest_settled": latest_settled,
        "rows": rows,
    }


def build_client_page(
    data_dir: Path = DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    docs_dir: Path = DOCS_DIR,
) -> Path:
    del reports_dir  # keep signature compatible with build_dashboard.py
    payload = _load_balancing_payload(data_dir=data_dir)
    payload_json = json.dumps(payload, separators=(",", ":"))
    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    latest_day = payload["latest_settled"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Client Desk — 24/7 Real-Time Portfolio Balancing</title>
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
      border: 1px solid #243044; border-left: 3px solid #38bdf8;
      border-radius: 4px; padding: 12px 15px; margin-bottom: 12px; font-size: 0.82rem; color: #cbd5e1;
    }}
    .intro b {{ color: #f3f4f6; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px;
      padding: 13px 15px; margin-bottom: 12px;
    }}
    .ctrl-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 12px; margin-top: 8px;
    }}
    .ctrl label {{
      display: flex; justify-content: space-between; font-size: 0.74rem; color: #cbd5e1; margin-bottom: 4px;
    }}
    .ctrl input[type=range] {{ width: 100%; accent-color: #f59e0b; }}
    .ctrl select {{
      width: 100%; background: #0f131c; color: #e5e7eb; border: 1px solid #2a3448;
      border-radius: 3px; padding: 5px 8px; font-size: 0.76rem;
    }}
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .win-btn {{
      background: #0f131c; color: #9ca3af; border: 1px solid #2a3448; border-radius: 3px;
      padding: 4px 10px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; cursor: pointer;
    }}
    .win-btn.active {{ color: #fbbf24; border-color: #f59e0b; background: rgba(245,158,11,0.12); }}
    .toggle-lbl {{
      display: inline-flex; align-items: center; gap: 6px; font-size: 0.76rem; color: #cbd5e1;
      cursor: pointer; background: #0f131c; border: 1px solid #2a3448; border-radius: 3px; padding: 5px 9px;
      margin-top: 16px;
    }}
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
    table {{ width: 100%; border-collapse: collapse; font-size: 0.77rem; }}
    th, td {{ text-align: right; padding: 6px 8px; border-bottom: 1px solid #1a202e; white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #788296; font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .tag {{
      display: inline-block; padding: 1px 6px; border-radius: 3px;
      font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; font-weight: 600;
    }}
    .t-buy {{ color: #f87171; background: rgba(239,68,68,0.12); }}
    .t-sell {{ color: #34d399; background: rgba(16,185,129,0.12); }}
    .t-gas {{ color: #fbbf24; background: rgba(245,158,11,0.12); }}
    .t-curt {{ color: #c084fc; background: rgba(192,132,252,0.14); }}
    .t-bal {{ color: #9ca3af; background: rgba(156,163,175,0.12); }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Client Desk — 24/7 Real-Time Balancing Simulator</h1>
        <div class="meta">Mocking how a regional Real-Time desk (like ACES Power in Maple Grove, MN) balances generation vs. load every hour in MISO</div>
      </div>
      <div class="meta mono">UPD {updated_utc}</div>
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
      <b>What a 24/7 RT desk actually does:</b> Start with a Day-Ahead plan (coal baseload + flexible natural gas + expected wind &amp; solar). When Real-Time surprises hit—customer load shifts, wind drops, or a unit trips—the trader <b>ramps natural gas first</b> to stay balanced, then <b>buys the shortfall</b> or <b>sells the excess</b> into MISO Real-Time (or curtails renewables if prices turn negative). <i>In real life one calm utility might only trade a few hours a day, but a desk managing dozens of co-ops and munis sees this loop constantly—turn on &ldquo;Exaggerated Swings&rdquo; to see that full hourly tempo on a single client.</i>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2 style="margin:0;">Client Fleet &amp; Real-Time Stress Controls</h2>
        <div class="btn-row">
          <button class="win-btn active" data-win="day" onclick="setWin('day', this)">Latest Day ({latest_day})</button>
          <button class="win-btn" data-win="live" onclick="setWin('live', this)">Live Window (Dec 23+)</button>
          <button class="win-btn" data-win="30" onclick="setWin('30', this)">Last 30 Days</button>
        </div>
      </div>
      <div class="ctrl-grid">
        <div class="ctrl">
          <label><span>Coal (baseload)</span><span class="mono" id="lbl-coal">200 MW</span></label>
          <input type="range" id="in-coal" min="0" max="400" step="10" value="200" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Natural Gas (max ramp)</span><span class="mono" id="lbl-gas">180 MW</span></label>
          <input type="range" id="in-gas" min="0" max="400" step="10" value="180" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Wind (MN North curve)</span><span class="mono" id="lbl-wind">70 MW</span></label>
          <input type="range" id="in-wind" min="0" max="250" step="10" value="70" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Solar (MN North curve)</span><span class="mono" id="lbl-solar">30 MW</span></label>
          <input type="range" id="in-solar" min="0" max="150" step="10" value="30" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Customer Peak Load</span><span class="mono" id="lbl-load">400 MW</span></label>
          <input type="range" id="in-load" min="180" max="650" step="10" value="400" oninput="renderAll()" />
        </div>
      </div>
      <div class="ctrl-grid" style="margin-top:10px; padding-top:10px; border-top:1px solid #1e2430;">
        <div class="ctrl">
          <label><span>Real-Time Surprise Size</span><span class="mono" id="lbl-swing">Exaggerated (2&times;)</span></label>
          <select id="in-swing" onchange="renderAll()">
            <option value="2" selected>Exaggerated Demo (2&times; — active every hour)</option>
            <option value="1">Normal Single Client (1&times; — calmer)</option>
            <option value="0">Zero Surprise (Forecast = Actual)</option>
          </select>
        </div>
        <div class="ctrl">
          <label style="display:block; margin-bottom:0;">&nbsp;</label>
          <label class="toggle-lbl">
            <input type="checkbox" id="in-derate" checked onchange="renderAll()" />
            Simulate a <b>60 MW plant derate</b> (2 PM&ndash;5 PM CT)
          </label>
        </div>
        <div class="ctrl">
          <label style="display:block; margin-bottom:0;">&nbsp;</label>
          <label class="toggle-lbl">
            <input type="checkbox" id="in-curtail" checked onchange="renderAll()" />
            Curtail Wind/Solar if RT price &lt; <b>$0/MWh</b>
          </label>
        </div>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Hours Needing Desk Action</div>
        <div class="val" id="k-actions">0 / 24</div>
        <div class="sub" id="k-actions-sub">Gas ramp, buy RT, sell RT, or curtail</div>
      </div>
      <div class="kpi">
        <div class="lbl">Net RT Market Cash Flow</div>
        <div class="val" id="k-cash">$0</div>
        <div class="sub" id="k-cash-sub">Sold excess minus bought shortfall</div>
      </div>
      <div class="kpi">
        <div class="lbl">Gas Fleet Ramp Range</div>
        <div class="val" id="k-gas">0&ndash;0 MW</div>
        <div class="sub">Flexible generation absorbing swings</div>
      </div>
      <div class="kpi">
        <div class="lbl">Biggest Single-Hour Gap</div>
        <div class="val" id="k-worst">0 MW</div>
        <div class="sub" id="k-worst-sub">After gas maxed out / hit floor</div>
      </div>
    </div>

    <div class="card">
      <h2 id="chart-title">Actual Supply (with Gas Ramping) vs. Customer Load ({latest_day})</h2>
      <div id="chart-bal" style="width:100%; height:315px;"></div>
      <div class="meta" style="margin-top:6px;">
        <b>Coal</b> runs steady as baseload, <b>Natural Gas</b> ramps dynamically to chase demand, and <b>Wind/Solar</b> move with the weather. Anywhere total supply misses the white <b>Actual Load</b> line, the RT trader buys or sells the gap in MISO Real-Time.
      </div>
    </div>

    <div class="card">
      <h2>24-Hour Real-Time Trader Log — {latest_day}</h2>
      <div class="scroll-x">
        <table>
          <thead>
            <tr>
              <th>Hour (CT)</th>
              <th>Actual Load</th>
              <th>Coal (Avail)</th>
              <th>Wind + Solar</th>
              <th>Gas Ramped</th>
              <th>RT Gap (MW)</th>
              <th>RT Price</th>
              <th>Desk Action</th>
              <th>Cash Impact ($)</th>
            </tr>
          </thead>
          <tbody id="log-tbody"></tbody>
        </table>
      </div>
    </div>

    <footer>Client Desk · Illustrative 24/7 balancing simulation on real MISO MINN.HUB RT prices, LRZ1 load shape &amp; North wind/solar profiles · Paper only</footer>
  </div>

  <script>
    const DATA = {payload_json};
    let activeWin = 'day';

    function fmtMoney(x, plus=false) {{
      return (x < 0 ? '−' : (plus && x > 0 ? '+' : '')) + '$' + Math.round(Math.abs(x)).toLocaleString();
    }}

    function setWin(w, btn) {{
      activeWin = w;
      document.querySelectorAll('.win-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderAll();
    }}

    // Deterministic pseudo-noise per date+hour so sliders move smoothly without flickering
    function wave(d, hr, seed) {{
      let h = seed;
      for (let i = 0; i < d.length; i++) h = (h * 31 + d.charCodeAt(i)) % 997;
      return Math.sin((hr + 1) * 0.9 + h * 0.37) * 0.7 + Math.cos((hr + 2) * 1.7 + h * 0.13) * 0.3;
    }}

    function simulateRow(r, cfg) {{
      const [d, hr, da, rt, wcf, scf, lcf] = r;
      const mult = cfg.swing;
      const loadFcst = cfg.peakLoad * lcf;
      const loadActual = Math.max(0, loadFcst * (1 + mult * 0.045 * wave(d, hr, 11)));

      const wActual = cfg.windMW * Math.max(0, Math.min(1, wcf + mult * 0.10 * wave(d, hr, 29)));
      const sActual = cfg.solarMW * (scf > 0.01 ? Math.max(0, Math.min(1, scf + mult * 0.08 * wave(d, hr, 47))) : 0);

      // Optional afternoon plant derate (2 PM - 5 PM CT)
      const derate = (cfg.derate && hr >= 14 && hr <= 16) ? Math.min(60, cfg.coalMW) : 0;
      const coalAvail = cfg.coalMW - derate;

      // Curtail renewables if RT turns negative and toggle is on
      let renOut = wActual + sActual;
      let curtailed = false;
      if (cfg.curtail && rt < 0 && renOut > 1) {{
        renOut = 0;
        curtailed = true;
      }}

      // RT Trader ramps Natural Gas first to close the gap (coal + ren vs actual load)
      const neededGas = loadActual - (coalAvail + renOut);
      const gasRamped = Math.max(0, Math.min(cfg.gasMW, neededGas));
      const supply = coalAvail + renOut + gasRamped;
      const imb = supply - loadActual; // + surplus sold, - shortfall bought
      const cash = imb * rt;

      let action = 'BALANCED', cls = 't-bal';
      if (curtailed) {{ action = 'CURTAIL REN'; cls = 't-curt'; }}
      else if (imb <= -1) {{ action = derate > 0 ? 'BUY RT (DERATE)' : 'BUY RT'; cls = 't-buy'; }}
      else if (imb >= 1) {{ action = 'SELL RT'; cls = 't-sell'; }}
      else if (derate > 0 && gasRamped > 0) {{ action = 'RAMP GAS (COVER)'; cls = 't-gas'; }}
      else if (gasRamped > 0) {{ action = 'RAMP GAS'; cls = 't-gas'; }}

      const needsAction = action !== 'BALANCED';
      return {{ d, hr, da, rt, loadActual, loadFcst, coalAvail, derate, wActual: curtailed ? 0 : wActual, sActual: curtailed ? 0 : sActual, gasRamped, supply, imb, cash, action, cls, needsAction }};
    }}

    function filterRows() {{
      const all = DATA.rows;
      if (!all.length) return [];
      const uniq = [...new Set(all.map(r => r[0]))].sort();
      let keep = uniq;
      if (activeWin === 'day') keep = [DATA.latest_settled];
      else if (activeWin === 'live') keep = uniq.filter(d => d >= DATA.live_start);
      const s = new Set(keep);
      return all.filter(r => s.has(r[0]));
    }}

    function renderAll() {{
      const cfg = {{
        coalMW: parseFloat(document.getElementById('in-coal').value),
        gasMW: parseFloat(document.getElementById('in-gas').value),
        windMW: parseFloat(document.getElementById('in-wind').value),
        solarMW: parseFloat(document.getElementById('in-solar').value),
        peakLoad: parseFloat(document.getElementById('in-load').value),
        swing: parseFloat(document.getElementById('in-swing').value),
        derate: document.getElementById('in-derate').checked,
        curtail: document.getElementById('in-curtail').checked,
      }};

      document.getElementById('lbl-coal').textContent = cfg.coalMW + ' MW';
      document.getElementById('lbl-gas').textContent = cfg.gasMW + ' MW';
      document.getElementById('lbl-wind').textContent = cfg.windMW + ' MW';
      document.getElementById('lbl-solar').textContent = cfg.solarMW + ' MW';
      document.getElementById('lbl-load').textContent = cfg.peakLoad + ' MW';
      document.getElementById('lbl-swing').textContent = cfg.swing === 2 ? 'Exaggerated (2×)' : (cfg.swing === 1 ? 'Normal (1×)' : 'Zero (0×)');

      const sim = filterRows().map(r => simulateRow(r, cfg));
      let actHrs = 0, netCash = 0, minGas = Infinity, maxGas = 0;
      let worstGap = 0, worstDesc = 'No RT market shortfall';

      for (const s of sim) {{
        if (s.needsAction) actHrs += 1;
        netCash += s.cash;
        minGas = Math.min(minGas, s.gasRamped);
        maxGas = Math.max(maxGas, s.gasRamped);
        if (Math.abs(s.imb) > Math.abs(worstGap)) {{
          worstGap = s.imb;
          worstDesc = s.d + ' ' + String(s.hr).padStart(2,'0') + ':00 @ $' + s.rt.toFixed(2) + '/MWh';
        }}
      }}
      if (!sim.length) minGas = 0;

      document.getElementById('k-actions').textContent = actHrs + ' / ' + sim.length;
      const kc = document.getElementById('k-cash');
      kc.textContent = fmtMoney(netCash, true);
      kc.className = 'val ' + (netCash >= 0 ? 'pos' : 'neg');
      document.getElementById('k-cash-sub').textContent = netCash >= 0 ? 'Net credit from RT sales' : 'Net cost of RT purchases';
      document.getElementById('k-gas').textContent = Math.round(minGas) + '–' + Math.round(maxGas) + ' MW';

      const kw = document.getElementById('k-worst');
      kw.textContent = (worstGap >= 0 ? '+' : '−') + Math.round(Math.abs(worstGap)) + ' MW';
      kw.className = 'val ' + (worstGap < -1 ? 'neg' : (worstGap > 1 ? 'pos' : ''));
      document.getElementById('k-worst-sub').textContent = worstDesc;

      if (activeWin === 'day') {{
        document.getElementById('chart-title').textContent = 'Actual Supply (Gas Ramping Live) vs. Customer Load (' + DATA.latest_settled + ')';
        const xs = sim.map(s => String(s.hr).padStart(2,'0') + ':00');
        Plotly.newPlot('chart-bal', [
          {{ x: xs, y: sim.map(s => s.coalAvail), type: 'bar', name: 'Coal (Avail)', marker: {{ color: '#64748b' }} }},
          {{ x: xs, y: sim.map(s => s.gasRamped), type: 'bar', name: 'Nat Gas (Ramped)', marker: {{ color: '#f59e0b' }} }},
          {{ x: xs, y: sim.map(s => s.wActual), type: 'bar', name: 'Wind', marker: {{ color: '#38bdf8' }} }},
          {{ x: xs, y: sim.map(s => s.sActual), type: 'bar', name: 'Solar', marker: {{ color: '#fde047' }} }},
          {{ x: xs, y: sim.map(s => s.loadFcst), type: 'scatter', mode: 'lines', name: 'DA Load Forecast', line: {{ color: '#94a3b8', width: 1.5, dash: 'dot' }} }},
          {{ x: xs, y: sim.map(s => s.loadActual), type: 'scatter', mode: 'lines+markers', name: 'Actual Load', line: {{ color: '#f9fafb', width: 2.4 }}, marker: {{ size: 4 }} }},
        ], {{
          barmode: 'stack',
          template: 'plotly_dark',
          paper_bgcolor: '#131722', plot_bgcolor: '#0d1118',
          margin: {{ l: 56, r: 16, t: 14, b: 48 }},
          legend: {{ orientation: 'h', y: -0.24, x: 0, font: {{ size: 10 }} }},
          xaxis: {{ gridcolor: '#1e2430' }},
          yaxis: {{ gridcolor: '#1e2430', title: 'MW' }},
          hovermode: 'x unified',
        }}, {{ responsive: true, displayModeBar: false }});
      }} else {{
        document.getElementById('chart-title').textContent = 'Daily Net Real-Time Imbalance (After Gas Ramping)';
        const byD = {{}};
        for (const s of sim) byD[s.d] = (byD[s.d] || 0) + s.imb;
        const ds = Object.keys(byD).sort();
        const vs = ds.map(d => byD[d]);
        const cs = vs.map(v => v >= 0 ? 'rgba(52,211,153,0.75)' : 'rgba(248,113,113,0.75)');
        Plotly.newPlot('chart-bal', [
          {{ x: ds, y: vs, type: 'bar', name: 'Net MWh', marker: {{ color: cs }},
             hovertemplate: '%{{x}}<br>Net: %{{y:+,.0f}} MWh<extra></extra>' }}
        ], {{
          template: 'plotly_dark',
          paper_bgcolor: '#131722', plot_bgcolor: '#0d1118',
          margin: {{ l: 60, r: 16, t: 14, b: 44 }},
          xaxis: {{ gridcolor: '#1e2430' }},
          yaxis: {{ gridcolor: '#1e2430', title: 'Net MWh (+ Sold / − Bought)' }},
          hovermode: 'x unified',
        }}, {{ responsive: true, displayModeBar: false }});
      }}

      // Always render latest day's 24-hour RT Trader Log
      const daySim = DATA.rows.filter(r => r[0] === DATA.latest_settled).map(r => simulateRow(r, cfg));
      let tb = '';
      for (const s of daySim) {{
        const cTxt = s.derate > 0 ? Math.round(s.coalAvail) + ' MW <span style="color:#f87171;">(−' + s.derate + ')</span>' : Math.round(s.coalAvail) + ' MW';
        tb += `<tr>
          <td class="mono">${{String(s.hr).padStart(2,'0')}}:00</td>
          <td class="mono">${{Math.round(s.loadActual)}} MW</td>
          <td class="mono">${{cTxt}}</td>
          <td class="mono">${{Math.round(s.wActual + s.sActual)}} MW</td>
          <td class="mono" style="color:#fbbf24;">${{Math.round(s.gasRamped)}} MW</td>
          <td class="mono ${{s.imb >= 1 ? 'pos' : (s.imb <= -1 ? 'neg' : '')}}">${{s.imb >= 0 ? '+' : '−'}}${{Math.abs(Math.round(s.imb))}} MW</td>
          <td class="mono">$${{s.rt.toFixed(2)}}</td>
          <td><span class="tag ${{s.cls}}">${{s.action}}</span></td>
          <td class="mono ${{s.cash >= 0 ? 'pos' : 'neg'}}">${{fmtMoney(s.cash, true)}}</td>
        </tr>`;
      }}
      document.getElementById('log-tbody').innerHTML = tb;
    }}

    renderAll();
  </script>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "client.html"
    out.write_text(html)
    logger.info("Built 24/7 Client Desk balancing page (%d hrs) -> %s", len(payload["rows"]), out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_client_page()
