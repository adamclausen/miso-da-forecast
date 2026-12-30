"""Build the simplified Client Desk page `docs/client.html`.

A clean, plain-English **portfolio balancing simulator** for a Midwest utility/generator
with Coal, Natural Gas, Wind, and Solar serving customer demand (Load). Every hour:
  - Supply > Load  -> Sell the extra MW into Real-Time
  - Supply < Load  -> Buy the missing MW from Real-Time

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

    # Keep last 30 settled days + latest day for the hourly schedule view
    settled = df[df["rt"].notna()].copy()
    dates_30 = sorted(settled["d"].unique())[-30:] if len(settled) else []
    settled = settled[settled["d"].isin(dates_30)].copy()

    # For hourly balance view, show latest settled day so every row has an actual RT price
    latest_settled = dates_30[-1] if dates_30 else ""

    rows = [
        [
            r.d,
            int(r.hr),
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
    del reports_dir  # read-only interface kept compatible with build_dashboard.py
    payload = _load_balancing_payload(data_dir=data_dir)
    payload_json = json.dumps(payload, separators=(",", ":"))
    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    latest_day = payload["latest_settled"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Client Desk — Portfolio Balancing Simulator</title>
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
    .wrap {{ max-width: 1160px; margin: 0 auto; padding: 14px 18px 40px; }}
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
      border-radius: 4px; padding: 12px 15px; margin-bottom: 12px; font-size: 0.83rem; color: #cbd5e1;
    }}
    .intro b {{ color: #f3f4f6; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px;
      padding: 13px 15px; margin-bottom: 12px;
    }}
    .ctrl-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px; margin-top: 8px;
    }}
    .ctrl label {{
      display: flex; justify-content: space-between; font-size: 0.75rem; color: #cbd5e1; margin-bottom: 4px;
    }}
    .ctrl input[type=range] {{ width: 100%; accent-color: #f59e0b; }}
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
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
      display: inline-block; padding: 1px 7px; border-radius: 3px;
      font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; font-weight: 600;
    }}
    .t-sell {{ color: #34d399; background: rgba(16,185,129,0.12); }}
    .t-buy {{ color: #f87171; background: rgba(239,68,68,0.12); }}
    .t-bal {{ color: #9ca3af; background: rgba(156,163,175,0.12); }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Client Desk — Real-Time Portfolio Balancing</h1>
        <div class="meta">Simulated Midwest utility fleet (Coal, Nat Gas, Wind, Solar) balancing supply against customer load · MISO <code>MINN.HUB</code></div>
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
      <b>Simple goal: keep the lights balanced.</b> The client owns mostly <b>coal &amp; natural gas</b> plus a growing slice of <b>wind &amp; solar</b> to serve their customers. Whenever they generate <b>too much</b> power, they sell the extra in Real-Time. Whenever they come up <b>short</b>, they have to buy the difference in Real-Time. <i>No profit-chasing strategies—just managing the imbalance.</i>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2 style="margin:0;">Client Fleet &amp; Customer Load</h2>
        <div class="btn-row">
          <button class="win-btn active" data-win="day" onclick="setWin('day', this)">Latest Day ({latest_day})</button>
          <button class="win-btn" data-win="live" onclick="setWin('live', this)">Live Window (Dec 23+)</button>
          <button class="win-btn" data-win="30" onclick="setWin('30', this)">Last 30 Days</button>
        </div>
      </div>
      <div class="ctrl-grid">
        <div class="ctrl">
          <label><span>Coal (steady output)</span><span class="mono" id="lbl-coal">200 MW</span></label>
          <input type="range" id="in-coal" min="0" max="400" step="10" value="200" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Natural Gas (steady output)</span><span class="mono" id="lbl-gas">150 MW</span></label>
          <input type="range" id="in-gas" min="0" max="400" step="10" value="150" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Wind (varies w/ MISO North)</span><span class="mono" id="lbl-wind">70 MW</span></label>
          <input type="range" id="in-wind" min="0" max="250" step="10" value="70" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Solar (varies w/ MISO North)</span><span class="mono" id="lbl-solar">30 MW</span></label>
          <input type="range" id="in-solar" min="0" max="150" step="10" value="30" oninput="renderAll()" />
        </div>
        <div class="ctrl">
          <label><span>Customer Peak Load</span><span class="mono" id="lbl-load">420 MW</span></label>
          <input type="range" id="in-load" min="150" max="650" step="10" value="420" oninput="renderAll()" />
        </div>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Net Energy Balance</div>
        <div class="val" id="k-bal">0 MWh</div>
        <div class="sub" id="k-bal-sub">+ means sold extra, − means bought short</div>
      </div>
      <div class="kpi">
        <div class="lbl">Net Real-Time Cash Flow</div>
        <div class="val" id="k-cash">$0</div>
        <div class="sub" id="k-cash-sub">Sold excess minus bought shortfall</div>
      </div>
      <div class="kpi">
        <div class="lbl">Surplus vs. Short Hours</div>
        <div class="val" id="k-hrs">0 / 0</div>
        <div class="sub">Hours long (sell) / short (buy)</div>
      </div>
      <div class="kpi">
        <div class="lbl">Biggest Single-Hour Shortfall</div>
        <div class="val" id="k-worst">0 MW</div>
        <div class="sub" id="k-worst-sub">Most MW we had to buy in 1 hour</div>
      </div>
    </div>

    <div class="card">
      <h2 id="chart-title">Hourly Supply vs. Customer Load ({latest_day})</h2>
      <div id="chart-bal" style="width:100%; height:310px;"></div>
      <div class="meta" style="margin-top:6px;">
        Stacked bars show your generation (Coal + Gas + Wind + Solar). The white line is what your customers need. Above the line = <b>sell excess in RT</b>; below the line = <b>buy shortfall in RT</b>.
      </div>
    </div>

    <div class="card">
      <h2>Hourly Balancing Log — {latest_day} (Real-Time Settlement)</h2>
      <div class="scroll-x">
        <table>
          <thead>
            <tr>
              <th>Hour (CT)</th>
              <th>Customer Load</th>
              <th>Coal + Gas</th>
              <th>Wind + Solar</th>
              <th>Total Supply</th>
              <th>Imbalance (MW)</th>
              <th>RT Price</th>
              <th>RT Action</th>
              <th>Cash Impact ($)</th>
            </tr>
          </thead>
          <tbody id="log-tbody"></tbody>
        </table>
      </div>
    </div>

    <footer>Client Desk · Read-only balancing view using real MISO MINN.HUB RT prices, LRZ1 load curve &amp; North wind/solar profiles</footer>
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
      const coalMW = parseFloat(document.getElementById('in-coal').value);
      const gasMW = parseFloat(document.getElementById('in-gas').value);
      const windMW = parseFloat(document.getElementById('in-wind').value);
      const solarMW = parseFloat(document.getElementById('in-solar').value);
      const peakLoad = parseFloat(document.getElementById('in-load').value);

      document.getElementById('lbl-coal').textContent = coalMW + ' MW';
      document.getElementById('lbl-gas').textContent = gasMW + ' MW';
      document.getElementById('lbl-wind').textContent = windMW + ' MW';
      document.getElementById('lbl-solar').textContent = solarMW + ' MW';
      document.getElementById('lbl-load').textContent = peakLoad + ' MW';

      const rows = filterRows();
      let netMWh = 0, netCash = 0, longHrs = 0, shortHrs = 0;
      let worstShortMW = 0, worstShortDesc = 'No shortfall hours';

      for (const r of rows) {{
        const [d, hr, rt, wcf, scf, lcf] = r;
        const load = peakLoad * lcf;
        const supply = coalMW + gasMW + windMW * wcf + solarMW * scf;
        const imb = supply - load;
        const cash = imb * rt;
        netMWh += imb;
        netCash += cash;
        if (imb >= 1) longHrs += 1;
        else if (imb <= -1) shortHrs += 1;
        if (imb < worstShortMW) {{
          worstShortMW = imb;
          worstShortDesc = d + ' ' + String(hr).padStart(2,'0') + ':00 @ $' + rt.toFixed(2) + '/MWh';
        }}
      }}

      const kb = document.getElementById('k-bal');
      kb.textContent = (netMWh >= 0 ? '+' : '−') + Math.round(Math.abs(netMWh)).toLocaleString() + ' MWh';
      kb.className = 'val ' + (netMWh >= 0 ? 'pos' : 'neg');
      document.getElementById('k-bal-sub').textContent = rows.length + ' hrs · ' + (netMWh >= 0 ? 'net seller' : 'net buyer');

      const kc = document.getElementById('k-cash');
      kc.textContent = fmtMoney(netCash, true);
      kc.className = 'val ' + (netCash >= 0 ? 'pos' : 'neg');
      document.getElementById('k-cash-sub').textContent = netCash >= 0 ? 'Net credit from selling excess' : 'Net cost to cover shortages';

      document.getElementById('k-hrs').textContent = longHrs + ' / ' + shortHrs;
      const kw = document.getElementById('k-worst');
      kw.textContent = worstShortMW < 0 ? Math.round(worstShortMW) + ' MW' : '0 MW';
      kw.className = 'val ' + (worstShortMW < -1 ? 'neg' : 'pos');
      document.getElementById('k-worst-sub').textContent = worstShortDesc;

      // Chart: Latest day hourly stack (when on day) OR daily net imbalance bar chart (when multi-day)
      if (activeWin === 'day') {{
        document.getElementById('chart-title').textContent = 'Hourly Supply vs. Customer Load (' + DATA.latest_settled + ')';
        const xs = rows.map(r => String(r[1]).padStart(2,'0') + ':00');
        const cArr = rows.map(() => coalMW);
        const gArr = rows.map(() => gasMW);
        const wArr = rows.map(r => windMW * r[3]);
        const sArr = rows.map(r => solarMW * r[4]);
        const lArr = rows.map(r => peakLoad * r[5]);
        Plotly.newPlot('chart-bal', [
          {{ x: xs, y: cArr, type: 'bar', name: 'Coal', marker: {{ color: '#64748b' }} }},
          {{ x: xs, y: gArr, type: 'bar', name: 'Nat Gas', marker: {{ color: '#f59e0b' }} }},
          {{ x: xs, y: wArr, type: 'bar', name: 'Wind', marker: {{ color: '#38bdf8' }} }},
          {{ x: xs, y: sArr, type: 'bar', name: 'Solar', marker: {{ color: '#fde047' }} }},
          {{ x: xs, y: lArr, type: 'scatter', mode: 'lines+markers', name: 'Customer Load', line: {{ color: '#f9fafb', width: 2.4 }}, marker: {{ size: 4 }} }},
        ], {{
          barmode: 'stack',
          template: 'plotly_dark',
          paper_bgcolor: '#131722', plot_bgcolor: '#0d1118',
          margin: {{ l: 56, r: 16, t: 14, b: 44 }},
          legend: {{ orientation: 'h', y: -0.22, x: 0, font: {{ size: 10 }} }},
          xaxis: {{ gridcolor: '#1e2430' }},
          yaxis: {{ gridcolor: '#1e2430', title: 'MW' }},
          hovermode: 'x unified',
        }}, {{ responsive: true, displayModeBar: false }});
      }} else {{
        document.getElementById('chart-title').textContent = 'Daily Net Imbalance (Sell Excess vs. Buy Shortfall)';
        const byD = {{}};
        for (const r of rows) {{
          const imb = (coalMW + gasMW + windMW * r[3] + solarMW * r[4]) - (peakLoad * r[5]);
          byD[r[0]] = (byD[r[0]] || 0) + imb;
        }}
        const ds = Object.keys(byD).sort();
        const vs = ds.map(d => byD[d]);
        const cs = vs.map(v => v >= 0 ? 'rgba(52,211,153,0.75)' : 'rgba(248,113,113,0.75)');
        Plotly.newPlot('chart-bal', [
          {{ x: ds, y: vs, type: 'bar', name: 'Daily Net MWh', marker: {{ color: cs }},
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

      // Always show Latest Day hourly log table
      const dayRows = DATA.rows.filter(r => r[0] === DATA.latest_settled);
      let tb = '';
      for (const r of dayRows) {{
        const [d, hr, rt, wcf, scf, lcf] = r;
        const load = peakLoad * lcf;
        const thermal = coalMW + gasMW;
        const ren = windMW * wcf + solarMW * scf;
        const supply = thermal + ren;
        const imb = supply - load;
        const cash = imb * rt;
        let act = '<span class="tag t-bal">Balanced</span>';
        if (imb >= 1) act = '<span class="tag t-sell">Sell Excess</span>';
        else if (imb <= -1) act = '<span class="tag t-buy">Buy Shortfall</span>';
        tb += `<tr>
          <td class="mono">${{String(hr).padStart(2,'0')}}:00</td>
          <td class="mono">${{Math.round(load)}} MW</td>
          <td class="mono">${{Math.round(thermal)}} MW</td>
          <td class="mono">${{Math.round(ren)}} MW</td>
          <td class="mono"><b>${{Math.round(supply)}} MW</b></td>
          <td class="mono ${{imb >= 1 ? 'pos' : (imb <= -1 ? 'neg' : '')}}">${{imb >= 0 ? '+' : '−'}}${{Math.abs(Math.round(imb))}} MW</td>
          <td class="mono">$${{rt.toFixed(2)}}</td>
          <td>${{act}}</td>
          <td class="mono ${{cash >= 0 ? 'pos' : 'neg'}}">${{fmtMoney(cash, true)}}</td>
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
    logger.info("Built simplified Client Desk balancing page (%d hrs) -> %s", len(payload["rows"]), out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_client_page()
