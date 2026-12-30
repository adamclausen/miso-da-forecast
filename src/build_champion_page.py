"""Build the dedicated Champion Model One-Pager `docs/champion.html`.

Dynamically lists every exact input feature (86 base Model A + 11 physical supply Model D = 97),
grouped by domain with plain-English meanings and anti-leakage cutoff tags, plus the live
decision rule and risk controls for `Ensemble (AD · Vol-Sized)`.
"""

from __future__ import annotations

import html as html_lib
import logging
from pathlib import Path

import pandas as pd

from features import get_feature_columns
from shadow_challenger import FEATURES_PATH, REPORTS_DIR, _attach_solar_outages

logger = logging.getLogger(__name__)
DOCS_DIR = Path("docs")


def _categorize(col: str) -> tuple[str, str, str]:
    """Return (category, plain_english, timing_tag)."""
    c = col.lower()
    if c.startswith("sf_") or c.startswith("out_"):
        if "sf_" in c:
            return ("Solar & Outages (Model D +11)", "MISO utility-scale solar forecast or 1h solar ramp.", "D-1 forecast")
        return ("Solar & Outages (Model D +11)", "MISO generation outage forecast (planned/forced/unplanned/derated MW).", "D-1 forecast")
    if "da_rt_spread" in c or "rt_lmp" in c or "rt_" in c or "dart" in c:
        return ("Real-Time & Spread Lags (≥48h)", "Historical RT price or DA−RT spread feature (strictly ≥48h lagged).", "≥48h safe")
    if "da_lmp" in c or "da_cong" in c or "da_energy" in c or "da_loss" in c or "da_mcc" in c or "da_mec" in c or "da_mlc" in c:
        return ("Day-Ahead Price Lags (≥24h)", "Prior Day-Ahead LMP or MEC/MCC/MLC component feature.", "≥24h safe")
    if "wind" in c or "wf_" in c or "ws_" in c or "dir_" in c or "gust" in c:
        return ("Wind Corridor & MISO Wind", "4-station 100m wind corridor (Fargo, Sioux Falls, Worthington, Mason City) or MISO wind forecast.", "D-1 forecast")
    if "lf_" in c or "load" in c or "mtlf" in c:
        return ("Load Forecasts (Demand)", "MISO / LRZ1 forecasted hourly electricity demand (MW).", "D-1 forecast")
    if any(k in c for k in ("temp", "hdd", "cdd", "hum", "dew", "precip", "cloud", "solar", "rad", "pressure", "msp", "wx_")):
        return ("Weather (Minneapolis KMSP)", "Forecast temperature, HDD/CDD, humidity, solar radiation, or surface weather.", "D-1 forecast")
    if any(k in c for k in ("hour", "dow", "day", "week", "month", "season", "holiday", "he", "is_")):
        return ("Calendar & Seasonality", "Hour of day, day of week, month, weekend, or holiday indicator.", "Static")
    return ("Other Market / Derived", "Derived model feature from historical/forecast inputs.", "Leak-free")


def _pretty_desc(col: str) -> str:
    _, base_desc, _ = _categorize(col)
    if col == "sf_north_mw":
        return "MISO North solar generation forecast (MW)."
    if col == "sf_miso_mw":
        return "System-wide MISO solar generation forecast (MW)."
    if col == "sf_north_ramp_1h":
        return "1-hour change in MISO North solar forecast (sunrise/sunset ramp, MW/h)."
    if col.startswith("out_"):
        parts = col.split("_")
        scope = "MISO North" if "north" in parts else "System-wide MISO"
        kind = parts[-1].title()
        return f"{scope} {kind.lower()} generation outage forecast (MW)."
    return base_desc


def build_champion_page(reports_dir: Path = REPORTS_DIR, docs_dir: Path = DOCS_DIR) -> Path:
    df = pd.read_parquet(FEATURES_PATH)
    a_cols = [c for c in get_feature_columns(df) if c in df.columns]
    _, extra_cols = _attach_solar_outages(df)
    d_cols = a_cols + extra_cols

    groups: dict[str, list[tuple[str, str, str, str]]] = {}
    order = [
        "Day-Ahead Price Lags (≥24h)",
        "Real-Time & Spread Lags (≥48h)",
        "Load Forecasts (Demand)",
        "Wind Corridor & MISO Wind",
        "Weather (Minneapolis KMSP)",
        "Calendar & Seasonality",
        "Solar & Outages (Model D +11)",
        "Other Market / Derived",
    ]
    for col in d_cols:
        cat, _, tag = _categorize(col)
        in_model = "A + D" if col in a_cols else "D only"
        groups.setdefault(cat, []).append((col, in_model, tag, _pretty_desc(col)))

    sections_html = []
    for cat in order:
        items = groups.get(cat, [])
        if not items:
            continue
        rows = "".join(
            f"<tr>"
            f"<td class='mono'><b>{html_lib.escape(col)}</b></td>"
            f"<td><span class='pill {'p-d' if mod == 'D only' else 'p-ad'}'>{mod}</span></td>"
            f"<td class='mono' style='color:#93c5fd;'>{html_lib.escape(tag)}</td>"
            f"<td style='color:#cbd5e1;'>{html_lib.escape(desc)}</td>"
            f"</tr>"
            for col, mod, tag, desc in items
        )
        open_attr = " open" if "Solar & Outages" in cat else ""
        sections_html.append(
            f"<details class='grp'{open_attr}>"
            f"<summary><span>{html_lib.escape(cat)}</span><span class='cnt'>{len(items)} inputs</span></summary>"
            f"<div class='scroll-x'><table>"
            f"<thead><tr><th>Feature Column</th><th>Model</th><th>Cutoff</th><th>What It Measures</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></details>"
        )

    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Champion Model One-Pager — MISO MINN.HUB</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: #0c0e14; color: #e5e7eb;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13px; line-height: 1.48;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 14px 18px 36px; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
      gap: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 8px; margin-bottom: 10px;
    }}
    h1 {{ font-size: 1.08rem; margin: 0; font-weight: 700; color: #f3f4f6; }}
    .meta {{ color: #788296; font-size: 0.76rem; }}
    .nav-strip {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
      padding: 6px 12px; margin-bottom: 12px; background: #111520;
      border: 1px solid #1e2430; border-radius: 4px; font-size: 0.74rem;
    }}
    .nav-strip a {{ color: #9ca3af; text-decoration: none; padding: 2px 7px; border-radius: 3px; font-weight: 500; }}
    .nav-strip a:hover {{ color: #f3f4f6; background: #1a2130; }}
    .nav-strip a.active {{ color: #fbbf24; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); font-weight: 600; }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px; margin-bottom: 12px;
    }}
    .kpi {{ background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 10px 12px; }}
    .kpi .lbl {{ font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.05em; color: #788296; }}
    .kpi .val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 600; color: #f3f4f6; margin-top: 2px; }}
    .kpi .sub {{ font-size: 0.71rem; color: #6b7280; margin-top: 2px; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px;
      padding: 13px 15px; margin-bottom: 12px;
    }}
    .card h3 {{ margin: 0 0 8px; font-size: 0.88rem; color: #f3f4f6; }}
    .rule-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; }}
    .rule-box {{ background: #0f131c; border: 1px solid #1f2738; border-radius: 4px; padding: 9px 11px; font-size: 0.78rem; }}
    .rule-box b {{ color: #f3f4f6; }}
    details.grp {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px;
      margin-bottom: 9px; overflow: hidden;
    }}
    details.grp summary {{
      cursor: pointer; padding: 10px 14px; font-weight: 600; font-size: 0.86rem; color: #f3f4f6;
      background: #151a26; display: flex; justify-content: space-between; align-items: center; list-style: none;
    }}
    details.grp summary::-webkit-details-marker {{ display: none; }}
    details.grp summary:hover {{ background: #1a2030; }}
    details.grp[open] summary {{ border-bottom: 1px solid #1e2430; }}
    .cnt {{ font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #93c5fd; }}
    .scroll-x {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.77rem; }}
    th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #1a202e; }}
    th {{ color: #788296; font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .pill {{ display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 0.67rem; font-family: 'JetBrains Mono', monospace; font-weight: 600; }}
    .p-ad {{ color: #93c5fd; background: rgba(59,130,246,0.12); }}
    .p-d {{ color: #34d399; background: rgba(16,185,129,0.12); }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Champion Model One-Pager — <code>Ensemble (AD · Vol-Sized)</code></h1>
        <div class="meta">Complete inventory of all <b>{len(d_cols)}</b> model inputs + execution &amp; risk controls · MISO <code>MINN.HUB</code></div>
      </div>
      <div class="meta mono">UPD {updated_utc}</div>
    </header>

    <div class="nav-strip mono">
      <a href="./overview.html">Overview</a>
      <a href="./index.html">Live Cockpit</a>
      <a href="./client.html">Client Desk</a>
      <a class="active" href="./champion.html">Champion (97)</a>
      <a href="./research.html">Research Lab</a>
      <a href="./models.html">Model Guide &amp; Math</a>
      <a href="./learn.html">Study Guide</a>
      <a href="./models.html#evolution">Changelog ▸</a>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Unique Model Inputs</div>
        <div class="val">{len(d_cols)}</div>
        <div class="sub">{len(a_cols)} Base (A) + {len(extra_cols)} Supply (D)</div>
      </div>
      <div class="kpi">
        <div class="lbl">540d OOS Net P&amp;L</div>
        <div class="val">+$44,488</div>
        <div class="sub">Dynamic Vol-Fee ($0.50&ndash;$5.00/MWh)</div>
      </div>
      <div class="kpi">
        <div class="lbl">Sharpe / Calmar</div>
        <div class="val">1.94 / 5.41</div>
        <div class="sub">MaxDD &minus;$8,217 &middot; ex-Jan-26 +$12,472</div>
      </div>
      <div class="kpi">
        <div class="lbl">Live Risk Controls</div>
        <div class="val">2 layers</div>
        <div class="sub">D&minus;2 vol-size + &minus;$5K DD brake</div>
      </div>
    </div>

    <div class="card">
      <h3>How It Makes a Decision (Every Hour, Before 09:30 CT Cutoff)</h3>
      <div class="rule-grid">
        <div class="rule-box"><b>1. Blend (50% A + 50% D)</b><br/>Averages <code>spread_p50</code> (expected median DA&minus;RT) and <code>spike_prob</code> (P(|DA&minus;RT| &gt; $100)) from HistGradientBoosting trees.</div>
        <div class="rule-box"><b>2. Direction Rule</b><br/><code>INC</code> if <code>p50 &gt; +$2</code> &amp; <code>spike &lt; 15%</code><br/><code>DEC</code> if <code>p50 &lt; &minus;$5</code> &amp; <code>spike &lt; 15%</code><br/><code>SKIP</code> if <code>spike &ge; 15%</code>.</div>
        <div class="rule-box"><b>3. Vol-Sizing (D&minus;2 std)</b><br/><code>size = clip(l2std / $20, 0.50, 1.50) MW</code><br/>Sizes down on calm days, up after volatile days.</div>
        <div class="rule-box"><b>4. Live Drawdown Brake</b><br/>If settled live equity drops <code>&gt; $5,000</code> below peak, automatically halves size (<code>0.5&times;</code>).</div>
      </div>
    </div>

    <div class="card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; padding:10px 14px;">
      <span class="meta">Every exact feature fed into <code>Model A ({len(a_cols)})</code> and <code>Model D ({len(d_cols)})</code> — generated straight from live code so it can never drift.</span>
      <span style="display:flex; gap:8px;">
        <button onclick="document.querySelectorAll('details.grp').forEach(d=>d.open=true)" style="background:#1a2232;border:1px solid #2c3850;color:#cbd5e1;border-radius:3px;padding:3px 9px;font-size:0.72rem;cursor:pointer;">Expand all</button>
        <button onclick="document.querySelectorAll('details.grp').forEach(d=>d.open=false)" style="background:#1a2232;border:1px solid #2c3850;color:#cbd5e1;border-radius:3px;padding:3px 9px;font-size:0.72rem;cursor:pointer;">Collapse all</button>
      </span>
    </div>

    {''.join(sections_html)}

    <footer>Champion One-Pager · Auto-generated from live feature definitions · Paper trading only</footer>
  </div>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "champion.html"
    out.write_text(html)
    logger.info("Built Champion One-Pager (%d features) -> %s", len(d_cols), out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_champion_page()
