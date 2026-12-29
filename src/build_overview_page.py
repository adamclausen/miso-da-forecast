"""Build the plain-English Portfolio / Project Overview page `docs/overview.html`.

Written in a natural, conversational, interview-ready tone so visitors (and hiring managers)
can quickly understand the goal, what the models look at, how the trading strategies work,
and how risk and honesty are handled—without textbook jargon.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")
DOCS_DIR = Path("docs")


def _load_live_snapshot(reports_dir: Path) -> tuple[int, str, str]:
    """Return (settled_days, leader_name, leader_pnl_str) from challenger_summary.json."""
    summary_path = reports_dir / "challenger_summary.json"
    if not summary_path.exists():
        return (0, "Live", "$0.00")
    try:
        data = json.loads(summary_path.read_text())
        leader_name = data.get("leader", "Model D (Solar+Outages)")
        settled = int(data.get("model_a", {}).get("settled_days", 0))
        pnl_val = None
        for key in ("model_a", "model_d", "challenger"):
            entry = data.get(key, {})
            if entry.get("name") == leader_name:
                pnl_val = float(entry.get("net_pnl", 0.0))
                break
        if pnl_val is None:
            pnl_val = float(data.get("model_d", {}).get("net_pnl", 0.0))
        sign = "+" if pnl_val >= 0 else "−"
        return (settled, leader_name, f"{sign}${abs(pnl_val):,.2f}")
    except Exception:
        logger.warning("Could not read %s for overview snapshot", summary_path, exc_info=True)
        return (0, "Live", "$0.00")


def build_overview_page(reports_dir: Path = REPORTS_DIR, docs_dir: Path = DOCS_DIR) -> Path:
    settled_days, leader_name, leader_pnl = _load_live_snapshot(reports_dir)
    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    live_line = (
        f"Currently running live every morning with <b>{settled_days} settled days</b> logged "
        f"(early leader: <b>{leader_name}</b> at <span class='mono' style='color:#34d399;'>{leader_pnl}</span>)."
        if settled_days > 0
        else "Currently running live every morning on GitHub Actions as paper trades settle."
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Project Overview — MISO MINN.HUB Virtual Trading Desk</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: #0c0e14; color: #e5e7eb;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13.5px; line-height: 1.62;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; padding: 14px 18px 42px; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
      gap: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 8px; margin-bottom: 10px;
    }}
    h1 {{ font-size: 1.15rem; margin: 0; font-weight: 700; color: #f3f4f6; }}
    h2 {{
      font-size: 0.96rem; margin: 0 0 8px; font-weight: 600; color: #f3f4f6;
      letter-spacing: -0.01em;
    }}
    h3 {{ font-size: 0.86rem; margin: 0 0 5px; font-weight: 600; color: #f3f4f6; }}
    p {{ margin: 0 0 10px; color: #cbd5e1; }}
    p:last-child {{ margin-bottom: 0; }}
    .meta {{ color: #788296; font-size: 0.76rem; }}
    .nav-strip {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
      padding: 6px 12px; margin-bottom: 14px; background: #111520;
      border: 1px solid #1e2430; border-radius: 4px; font-size: 0.74rem;
    }}
    .nav-strip a {{ color: #9ca3af; text-decoration: none; padding: 2px 7px; border-radius: 3px; font-weight: 500; }}
    .nav-strip a:hover {{ color: #f3f4f6; background: #1a2130; }}
    .nav-strip a.active {{ color: #fbbf24; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); font-weight: 600; }}
    .hero {{
      background: linear-gradient(135deg, #131926 0%, #10141f 100%);
      border: 1px solid #243044; border-left: 3px solid #f59e0b;
      border-radius: 5px; padding: 18px 20px; margin-bottom: 14px;
    }}
    .hero-eyebrow {{
      font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; text-transform: uppercase;
      letter-spacing: 0.08em; color: #fbbf24; margin-bottom: 6px;
    }}
    .hero h2 {{ font-size: 1.18rem; margin-bottom: 8px; color: #f9fafb; }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px; margin-bottom: 14px;
    }}
    .kpi {{ background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 11px 13px; }}
    .kpi .lbl {{ font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.05em; color: #788296; }}
    .kpi .val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.16rem; font-weight: 600; color: #f3f4f6; margin-top: 2px; }}
    .kpi .sub {{ font-size: 0.71rem; color: #8590a6; margin-top: 2px; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 5px;
      padding: 15px 18px; margin-bottom: 14px;
    }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 11px; margin-top: 10px; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 10px; }}
    .subbox {{
      background: #0f131c; border: 1px solid #1f2738; border-radius: 4px; padding: 12px 13px;
    }}
    .subbox p {{ font-size: 0.81rem; line-height: 1.54; color: #cbd5e1; }}
    .tag {{
      display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.65rem;
      font-weight: 600; padding: 2px 6px; border-radius: 3px; margin-bottom: 6px;
      text-transform: uppercase; letter-spacing: 0.04em;
    }}
    .t-inc {{ color: #34d399; background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.28); }}
    .t-dec {{ color: #f87171; background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.28); }}
    .t-skip {{ color: #9ca3af; background: rgba(156,163,175,0.12); border: 1px solid rgba(156,163,175,0.25); }}
    .t-blue {{ color: #93c5fd; background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.28); }}
    .t-gold {{ color: #fbbf24; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); }}
    .strat-card {{
      background: #0f131c; border: 1px solid #1f2738; border-radius: 4px; padding: 13px 14px;
    }}
    .strat-card.champ {{
      border-color: rgba(245,158,11,0.5); background: #141720;
    }}
    .strat-stat {{
      font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #93c5fd;
      margin-top: 8px; padding-top: 7px; border-top: 1px solid #1e2636;
    }}
    ul.clean {{ margin: 6px 0 0; padding-left: 18px; color: #cbd5e1; }}
    ul.clean li {{ margin-bottom: 6px; font-size: 0.83rem; line-height: 1.52; }}
    ul.clean li b {{ color: #f3f4f6; }}
    .links-row {{
      display: flex; flex-wrap: wrap; gap: 9px; margin-top: 10px;
    }}
    .link-pill {{
      display: inline-block; padding: 6px 12px; border-radius: 4px; font-size: 0.76rem;
      font-family: 'JetBrains Mono', monospace; text-decoration: none;
      background: #171e2d; border: 1px solid #2b364d; color: #cbd5e1;
    }}
    .link-pill:hover {{ border-color: #f59e0b; color: #fde68a; }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 22px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Project Overview — MISO Day-Ahead Virtual Trading Desk</h1>
        <div class="meta">Plain-English walkthrough of the goal, the inputs, the trading strategies, and how risk is managed · <code>MINN.HUB</code></div>
      </div>
      <div class="meta mono">UPD {updated_utc}</div>
    </header>

    <div class="nav-strip mono">
      <a class="active" href="./overview.html">Overview</a>
      <a href="./index.html">Live Cockpit</a>
      <a href="./champion.html">Champion (97)</a>
      <a href="./research.html">Research Lab</a>
      <a href="./models.html">Model Guide &amp; Math</a>
      <a href="./learn.html">Study Guide</a>
    </div>

    <section class="hero">
      <div class="hero-eyebrow">Why I Built This</div>
      <h2>Learning wholesale power markets by testing real signals against real prices</h2>
      <p>
        Wholesale electricity prices are cleared twice: once the day before (<b>Day-Ahead</b>) based on forecasts,
        and again live every five minutes (<b>Real-Time</b>) based on what actually happens on the grid.
        The gap between those two prices is where virtual traders make or lose money.
      </p>
      <p>
        My goal with this project was simple: pull together public grid, weather, wind, solar, and outage data,
        test which inputs actually move Day-Ahead vs. Real-Time prices in Minnesota (<code>MINN.HUB</code>),
        and build an automated paper-trading desk that places trades every morning <i>before</i> the 9:30 AM CT cutoff.
        No real money is on the line—it's a hands-on way to understand energy markets, test ideas honestly,
        and track whether a disciplined process holds up on live days.
      </p>
      <p style="font-size:0.8rem; color:#9ca3af;">{live_line}</p>
    </section>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Lead Strategy (18-Mo Test)</div>
        <div class="val">+$44,488</div>
        <div class="sub">$100K paper start · Sharpe 1.94</div>
      </div>
      <div class="kpi">
        <div class="lbl">Inputs Tracked Daily</div>
        <div class="val">97</div>
        <div class="sub">Prices, load, wind, solar, outages, weather</div>
      </div>
      <div class="kpi">
        <div class="lbl">Strict Bid Cutoff</div>
        <div class="val">09:30 CT</div>
        <div class="sub">Zero future peeking · automated daily</div>
      </div>
      <div class="kpi">
        <div class="lbl">Realistic Cost Model</div>
        <div class="val">$0.50–$5</div>
        <div class="sub">Per MWh fee · scales up when choppy</div>
      </div>
    </div>

    <div class="card">
      <h2>How Virtual Power Trading Works (The 30-Second Version)</h2>
      <p>
        A virtual trade doesn't own a power plant or deliver electricity to anyone.
        You're strictly making a financial call on each hour of tomorrow: will the Day-Ahead price end up
        <b>higher</b> or <b>lower</b> than tomorrow's Real-Time price?
      </p>
      <div class="grid-3">
        <div class="subbox">
          <span class="tag t-inc">INC (Sell DA / Buy RT)</span>
          <h3>"DA looks too expensive"</h3>
          <p>
            If the model expects Day-Ahead to clear above Real-Time, it takes an <b>INC</b> position.
            Historically, this happens a lot on normal days because utilities often pay a small cushion
            in Day-Ahead just to lock in supply.
          </p>
        </div>
        <div class="subbox">
          <span class="tag t-dec">DEC (Buy DA / Sell RT)</span>
          <h3>"RT could run hotter"</h3>
          <p>
            If forecasts point to tight supply or surprising demand that pushes Real-Time above Day-Ahead,
            the model takes a <b>DEC</b> position. It requires a bigger expected gap (&minus;$5/MWh) before
            stepping in because upside spikes hurt fast.
          </p>
        </div>
        <div class="subbox">
          <span class="tag t-skip">Skip (Sit Out)</span>
          <h3>"Too chaotic to guess"</h3>
          <p>
            Whenever the model's storm-chance alarm hits <b>15% or higher</b>—meaning a wild $100+ swing
            is on the table—it simply passes on that hour. Avoiding a few ugly blowouts matters more than
            chasing every small gain.
          </p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>What the Models Are Actually Looking At</h2>
      <p>
        Every morning before the Day-Ahead auction closes, the pipeline refreshes six buckets of public data.
        Everything is strictly time-stamped so the model only ever sees what a real trader could actually see
        at 9:30 AM Central the day before.
      </p>
      <div class="grid-3">
        <div class="subbox">
          <h3>Recent Day-Ahead Prices</h3>
          <p>Yesterday's cleared DA prices and their components (energy, congestion, losses) — always at least 24 hours old.</p>
        </div>
        <div class="subbox">
          <h3>Past Real-Time &amp; Spreads</h3>
          <p>How Real-Time actually settled and how big recent DA&minus;RT swings were — lagged at least 48 hours so there's zero cheating.</p>
        </div>
        <div class="subbox">
          <h3>Electricity Demand</h3>
          <p>MISO's official hourly load forecasts for both the broader grid and Minnesota's local zone (LRZ1).</p>
        </div>
        <div class="subbox">
          <h3>Upwind Wind Corridor</h3>
          <p>100-meter wind speed forecasts across four stations west/southwest of the Twin Cities: Fargo, Sioux Falls, Worthington, and Mason City.</p>
        </div>
        <div class="subbox">
          <h3>Weather &amp; Calendar</h3>
          <p>Minneapolis temperature, heating/cooling demand, humidity, cloud cover, plus hour of day, weekends, and holidays.</p>
        </div>
        <div class="subbox">
          <h3>Solar &amp; Generator Outages</h3>
          <p>The 11 supply-side inputs added in Model D: MISO solar forecasts, sunrise/sunset ramps, and planned/forced plant outages.</p>
        </div>
      </div>
      <p style="margin-top:10px; font-size:0.78rem; color:#8590a6;">
        Want to see every exact input name? Check the <a href="./champion.html" style="color:#fbbf24; text-decoration:none;">Champion (97) one-pager ▸</a>.
      </p>
    </div>

    <div class="card">
      <h2>The 4 Trading Strategies Running Live</h2>
      <p>
        Instead of putting all my faith in one version, I run four strategies side by side every day so I can
        see directly what each change actually adds (or takes away).
      </p>
      <div class="grid-2">
        <div class="strat-card">
          <span class="tag t-blue">Baseline · 1.0 MW Flat</span>
          <h3>Model A (Base)</h3>
          <p>
            The starting benchmark. Uses 86 inputs (prices, load, wind corridor, weather, calendar) and bets a
            straight 1.0 MW whenever it sees a clear edge and the spike alarm is quiet.
          </p>
          <div class="strat-stat">Role: Control group to measure upgrades against</div>
        </div>
        <div class="strat-card">
          <span class="tag t-blue">Physical Supply · 1.0 MW Flat</span>
          <h3>Model D (Solar + Outages)</h3>
          <p>
            Takes everything in Model A and adds 11 solar and generator-outage forecasts (97 total inputs).
            Especially useful on sunny or windy days when midday generation pushes Real-Time prices down hard.
          </p>
          <div class="strat-stat">Role: Tests whether grid supply data adds real edge</div>
        </div>
        <div class="strat-card champ">
          <span class="tag t-gold">Lead Strategy · Dynamic Size</span>
          <h3>Ensemble (AD · Vol-Sized)</h3>
          <p>
            Blends Model A and Model D 50/50 so neither model's blind spot dominates. On top of that, it scales
            bet size between <b>0.5 MW and 1.5 MW</b> using price choppiness from two days prior—betting lighter
            in sleepy weeks and bigger when spreads actually move.
          </p>
          <div class="strat-stat">540d OOS: +$44,488 · Sharpe 1.94 · MaxDD &minus;$8,217</div>
        </div>
        <div class="strat-card">
          <span class="tag t-skip">Diversification Check · 1.0 MW Total</span>
          <h3>3-Hub Equal (MINN + IL + IN)</h3>
          <p>
            Runs the same full-feature Ensemble across three Midwest hubs—Minnesota, Illinois, and Indiana—with
            <b>0.33 MW</b> in each and each hub's own local weather and load data. Tests whether spreading out
            smooths the ride enough to justify lower peak profit.
          </p>
          <div class="strat-stat">540d OOS: +$33,716 · Sharpe 1.65 · MaxDD &minus;$7,690</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>How I Think About Risk ("Don't Blow Up" Rules)</h2>
      <div class="grid-3">
        <div class="subbox">
          <h3>The Storm-Chance Alarm</h3>
          <p>
            Think of it like a weather app's rain percentage. If the model thinks there's at least a <b>15% chance</b>
            of a $100+ price swing in an hour, it steps aside. Across the 10 worst market days in the backtest,
            this rule alone saved over <b>$26,000</b>.
          </p>
        </div>
        <div class="subbox">
          <h3>Sizing &amp; Drawdown Brake</h3>
          <p>
            On quiet stretches the Ensemble naturally dials back its bet size, so it uses less risk when there's
            less to win. If live equity ever drops more than <b>$5,000</b> below its peak, a brake automatically
            cuts position sizes in half until things recover.
          </p>
        </div>
        <div class="subbox">
          <h3>Honest Trading Costs</h3>
          <p>
            Every MWh traded pays a simulated fee that starts at <b>$0.50/MWh</b> in calm markets and climbs up to
            <b>$5.00/MWh</b> when swings get wild. That keeps the backtest from assuming "free money" during the
            exact hours that are hardest to trade in real life.
          </p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Keeping Myself Honest (Lessons &amp; What Didn't Work)</h2>
      <ul class="clean">
        <li><b>No peeking at the future:</b> Every model input obeys the 9:30 AM CT cutoff, and backtests always train on past dates before predicting future dates.</li>
        <li><b>Being upfront about outliers:</b> One huge cold snap (January 2026) drove about 72% of Minnesota's 18-month backtest profit. I track the <i>without-January</i> return too (+$12,472) so I don't fool myself into thinking every month looks like a polar vortex.</li>
        <li><b>Killing ideas that didn't earn their spot:</b> I tested adding Louisiana and Michigan hubs, splitting up/down spike alarms, layering weather-model disagreement, and adding DA binding constraints. When an idea hurt performance or just traded away too much profit, it stayed out of the live stack.</li>
        <li><b>Right now — hands off and validate:</b> All four live models are frozen and running automatically on GitHub Actions. The plan is to gather <b>30–60 real live days</b> (including at least a couple of real spike days) before touching any live rules.</li>
      </ul>
    </div>

    <div class="card">
      <h2>In a Nutshell (Quick Summary)</h2>
      <ul class="clean">
        <li><b>What it is:</b> An automated, pure-financial paper-trading desk for MISO Minnesota Day-Ahead electricity, built from scratch with public data.</li>
        <li><b>What makes it practical:</b> Strict no-cheating cutoffs, realistic volatility-based fees, automated daily runs, and clear risk controls that prioritize staying in the game.</li>
        <li><b>What I'm learning:</b> How wind ramps, solar duck curves, plant outages, and weather uncertainty translate directly into price spreads—and how hard it actually is to beat a simple baseline after costs.</li>
      </ul>
      <div class="links-row">
        <a class="link-pill" href="./index.html">Live Cockpit ▸</a>
        <a class="link-pill" href="./champion.html">All 97 Inputs ▸</a>
        <a class="link-pill" href="./research.html">Research Lab &amp; Tests ▸</a>
        <a class="link-pill" href="./models.html">Model Guide &amp; Math ▸</a>
        <a class="link-pill" href="./learn.html">Study Guide ▸</a>
      </div>
    </div>

    <footer>Project Overview · MISO MINN.HUB Paper-Trading Desk · Educational &amp; Portfolio Project (No Live Orders)</footer>
  </div>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "overview.html"
    out.write_text(html)
    logger.info("Built Overview page -> %s", out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_overview_page()
