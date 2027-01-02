"""Build the plain-English Portfolio / Project Overview page `docs/overview.html`.

Static page (not auto-rebuilt daily) written as a natural, interview-ready walkthrough
of the goal, position logic, model inputs (with rough split-gain weights), live strategies,
risk rules, and lessons learned. Run manually if you want to refresh the snapshot.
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
        f"Running live every morning with <b>{settled_days} settled days</b> logged so far "
        f"(early leader: <b>{leader_name}</b> at <span class='mono' style='color:#34d399;'>{leader_pnl}</span>)."
        if settled_days > 0
        else "Running live every morning on GitHub Actions as paper trades settle."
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
      display: grid; grid-template-columns: repeat(3, 1fr);
      gap: 10px; margin-bottom: 14px;
    }}
    @media (max-width: 640px) {{ .kpis {{ grid-template-columns: 1fr; }} }}
    .kpi {{ background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 11px 14px; }}
    .kpi .lbl {{ font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.05em; color: #788296; }}
    .kpi .val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.18rem; font-weight: 600; color: #f3f4f6; margin-top: 2px; }}
    .kpi .sub {{ font-size: 0.72rem; color: #8590a6; margin-top: 2px; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 5px;
      padding: 15px 18px; margin-bottom: 14px;
    }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 11px; margin-top: 10px; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; margin-top: 10px; }}
    .subbox {{
      background: #0f131c; border: 1px solid #1f2738; border-radius: 4px; padding: 12px 13px;
    }}
    .subbox p {{ font-size: 0.81rem; line-height: 1.54; color: #cbd5e1; }}
    .inp-head {{
      display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 5px;
    }}
    .inp-pct {{
      font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 600; color: #fbbf24;
      white-space: nowrap;
    }}
    .inp-pct.mid {{ color: #93c5fd; }}
    .inp-pct.low {{ color: #9ca3af; }}
    .bar-track {{
      height: 4px; background: #1c2433; border-radius: 2px; overflow: hidden; margin-bottom: 8px;
    }}
    .bar-fill {{ height: 100%; border-radius: 2px; background: #f59e0b; }}
    .bar-fill.mid {{ background: #3b82f6; }}
    .bar-fill.low {{ background: #64748b; }}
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
        <div class="meta">Walkthrough of the goal, position logic, model inputs, live strategies, and risk framework · <code>MINN.HUB</code></div>
      </div>
      <div class="meta mono">STATIC · {updated_utc}</div>
    </header>

    <div class="nav-strip mono">
      <a class="active" href="./overview.html">Overview</a>
      <a href="./index.html">Live Cockpit</a>
      <a href="./client.html">Client Desk</a>
      <a href="./champion.html">Champion (97)</a>
      <a href="./research.html">Research Lab</a>
      <a href="./models.html">Model Guide &amp; Math</a>
      <a href="./learn.html">Study Guide</a>
    </div>

    <section class="hero">
      <div class="hero-eyebrow">Project Goal</div>
      <h2>Testing real-world grid signals against Day-Ahead vs. Real-Time spreads</h2>
      <p>
        I built this to dig into what actually drives the spread between Day-Ahead and Real-Time pricing
        in Minnesota (<code>MINN.HUB</code>) and test whether public grid, weather, wind, solar, and outage
        data can support a disciplined virtual trading process.
      </p>
      <p>
        Every morning before the <b>9:30 AM CT</b> Day-Ahead cutoff, the pipeline pulls fresh forecasts,
        runs four strategies side by side, and logs paper trades with zero future peeking—so I can evaluate
        ideas honestly on live settlements instead of trusting a backtest on paper.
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
    </div>

    <div class="card">
      <h2>Position Types &amp; Trade Logic</h2>
      <p>
        For each hour of the operating day, the models take one of three stances based on expected spread
        (DA&minus;RT) and the probability of a $100+ blowout.
      </p>
      <div class="grid-3">
        <div class="subbox">
          <span class="tag t-inc">INC (Sell DA / Buy RT)</span>
          <h3>Expected spread &gt; +$2/MWh</h3>
          <p>
            Taken when Day-Ahead looks rich relative to expected Real-Time clearing and tail risk is quiet.
            This is the desk's bread-and-butter side on normal days where DA carries a modest risk premium.
          </p>
        </div>
        <div class="subbox">
          <span class="tag t-dec">DEC (Buy DA / Sell RT)</span>
          <h3>Expected spread &lt; &minus;$5/MWh</h3>
          <p>
            Taken when tight supply or strong demand points to Real-Time trading above Day-Ahead.
            I set a higher hurdle here (&minus;$5 vs. +$2) because upside price spikes carry asymmetric risk.
          </p>
        </div>
        <div class="subbox">
          <span class="tag t-skip">Skip (Flat)</span>
          <h3>Spike probability &ge; 15%</h3>
          <p>
            Whenever the model flags at least a 15% chance of a $100+ swing, it sits the hour out.
            Staying flat through unstable hours matters more to long-term P&amp;L than squeezing extra trades.
          </p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>What the Models Are Looking At (Rough Weight)</h2>
      <p>
        Six buckets of public data refresh daily before the cutoff. Ordered below from the heaviest drivers
        down to supporting context so it's clear what actually moves the needle:
      </p>
      <div class="grid-3">
        <div class="subbox">
          <div class="inp-head"><h3>Recent Day-Ahead Prices</h3><span class="inp-pct">~33%</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:33%"></div></div>
          <p>Heavy lifter. Prior cleared DA prices and components (energy, congestion, losses, &ge;24h old) anchor what the market is already pricing in.</p>
        </div>
        <div class="subbox">
          <div class="inp-head"><h3>Solar &amp; Generator Outages</h3><span class="inp-pct">~18%</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:18%"></div></div>
          <p>Big swing factor—and what <code>Model D</code> adds. Sunrise/sunset solar ramps and planned/forced outages directly shift RT supply.</p>
        </div>
        <div class="subbox">
          <div class="inp-head"><h3>Electricity Demand (Load)</h3><span class="inp-pct mid">~15%</span></div>
          <div class="bar-track"><div class="bar-fill mid" style="width:15%"></div></div>
          <p>Moderate on calm days (~8%), but jumps to <b>~22%</b> in the spike alarm when high MISO / LRZ1 load pushes the grid onto peakers.</p>
        </div>
        <div class="subbox">
          <div class="inp-head"><h3>Upwind Wind Corridor</h3><span class="inp-pct mid">~13%</span></div>
          <div class="bar-track"><div class="bar-fill mid" style="width:13%"></div></div>
          <p>Steady driver. 100m wind forecasts across Fargo, Sioux Falls, Worthington, and Mason City capture wind rolling east into Minnesota.</p>
        </div>
        <div class="subbox">
          <div class="inp-head"><h3>Weather &amp; Calendar</h3><span class="inp-pct mid">~13%</span></div>
          <div class="bar-track"><div class="bar-fill mid" style="width:13%"></div></div>
          <p>Supporting context—Minneapolis temperature, heating/cooling load, clouds, hour of day, weekends, and holidays.</p>
        </div>
        <div class="subbox">
          <div class="inp-head"><h3>Past Real-Time &amp; Spreads</h3><span class="inp-pct low">~8%</span></div>
          <div class="bar-track"><div class="bar-fill low" style="width:8%"></div></div>
          <p>Minor factor. Strictly lagged &ge;48h to avoid leakage—helpful for recent volatility context, but too stale to drive big calls alone.</p>
        </div>
      </div>
      <p style="margin-top:10px; font-size:0.75rem; color:#788296;">
        Rough weights reflect average tree split-gain share in live <code>Model D</code> (blending the spread forecast and spike alarm)—intended as directional intuition, not exact static weights. Full feature list on <a href="./champion.html" style="color:#fbbf24; text-decoration:none;">Champion (97) ▸</a>.
      </p>
    </div>

    <div class="card">
      <h2>The 4 Trading Strategies Running Live</h2>
      <p>
        I run four strategies side by side every day so each upgrade has a clean control group to beat.
      </p>
      <div class="grid-2">
        <div class="strat-card">
          <span class="tag t-blue">Baseline · 1.0 MW Flat</span>
          <h3>Model A (Base)</h3>
          <p>
            The starting benchmark. Uses 86 inputs (prices, load, wind corridor, weather, calendar) and bids a
            straight 1.0 MW whenever it sees a clear edge and the spike alarm is quiet.
          </p>
          <div class="strat-stat">Role: Control group to measure upgrades against</div>
        </div>
        <div class="strat-card">
          <span class="tag t-blue">Physical Supply · 1.0 MW Flat</span>
          <h3>Model D (Solar + Outages)</h3>
          <p>
            Takes Model A and adds 11 solar and generator-outage forecasts (97 total inputs).
            Especially useful on sunny or windy days when midday generation pushes Real-Time prices down hard.
          </p>
          <div class="strat-stat">Role: Tests whether grid supply data adds real edge</div>
        </div>
        <div class="strat-card champ">
          <span class="tag t-gold">Lead Strategy · Dynamic Size</span>
          <h3>Ensemble (AD · Vol-Sized)</h3>
          <p>
            Blends Model A and Model D 50/50 so neither model's blind spot dominates. Scales bet size between
            <b>0.5 MW and 1.5 MW</b> using realized choppiness from two days prior—betting lighter in calm
            weeks and stepping up when spreads actually move.
          </p>
          <div class="strat-stat">540d OOS: +$44,488 · Sharpe 1.94 · MaxDD &minus;$8,217</div>
        </div>
        <div class="strat-card">
          <span class="tag t-skip">Diversification Check · 1.0 MW Total</span>
          <h3>3-Hub Equal (MINN + IL + IN)</h3>
          <p>
            Runs the same full-feature Ensemble across three Midwest hubs—Minnesota, Illinois, and Indiana—at
            <b>0.33 MW</b> each with local weather and load data. Tests whether geographic diversification
            smooths drawdowns enough to justify lower peak profit.
          </p>
          <div class="strat-stat">540d OOS: +$33,716 · Sharpe 1.65 · MaxDD &minus;$7,690</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Risk Controls &amp; Trading Costs</h2>
      <div class="grid-3">
        <div class="subbox">
          <h3>The Storm-Chance Alarm</h3>
          <p>
            Think of it like a weather app's rain percentage. If the model estimates at least a <b>15% chance</b>
            of a $100+ swing in an hour, it stays flat. Across the 10 worst days in the backtest, that single
            filter saved over <b>$26,000</b>.
          </p>
        </div>
        <div class="subbox">
          <h3>Sizing &amp; Drawdown Brake</h3>
          <p>
            In sleepy weeks the Ensemble naturally sizes down so capital isn't sitting in low-reward hours.
            If settled live equity drops more than <b>$5,000</b> below its peak, a brake cuts position sizes
            in half automatically until things recover.
          </p>
        </div>
        <div class="subbox">
          <h3>Dynamic Cost Assumptions</h3>
          <p>
            Every MWh traded pays a simulated fee starting at <b>$0.50/MWh</b> in calm markets and scaling up
            to <b>$5.00/MWh</b> when swings widen. That keeps results grounded instead of assuming frictionless
            fills during the hardest hours to trade.
          </p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Keeping Myself Honest (Lessons &amp; Discipline)</h2>
      <ul class="clean">
        <li><b>Strict anti-leakage cutoff:</b> Every input obeys the 9:30 AM CT bid window, and backtests always train strictly on past dates before predicting forward.</li>
        <li><b>Calling out regime concentration:</b> One polar vortex month (January 2026) drove about 72% of Minnesota's 18-month backtest profit. I track the <i>ex-January</i> number alongside it (+$12,472) so expectations stay realistic.</li>
        <li><b>Killing ideas that don't earn their spot:</b> I tested adding Louisiana and Michigan hubs, splitting up/down spike alarms, layering weather-model disagreement, and adding DA binding constraints. Anything that hurt performance—or gave up too much return for marginal smoothing—stayed offline.</li>
        <li><b>Current phase — live validation:</b> All four strategies are frozen and running automatically every morning. Next milestone is <b>30–60 true live days</b> (including at least 1–2 real spike events) before adjusting any live rules.</li>
      </ul>
    </div>

    <div class="card">
      <h2>What a Real Trading Desk Would Also Have</h2>
      <p>
        Everything here runs on free public data so I can learn the market and test ideas honestly.
        In a real trading seat, a firm would layer in a few extra inputs that sit behind expensive
        vendor licenses or grid-security rules:
      </p>
      <div class="grid-3">
        <div class="subbox">
          <h3>Live Generator Telemetry</h3>
          <p>
            Paid feeds (like Wood Mackenzie/Genscape or Yes Energy) showing real-time plant output
            and sudden unit trips before they show up in public outage reports.
          </p>
        </div>
        <div class="subbox">
          <h3>Local Intraday Gas Pricing</h3>
          <p>
            Live regional natural gas quotes (e.g., Northern Ventura or Demarc via ICE, Platts, or NGI),
            rather than lagged national Henry Hub spot prices.
          </p>
        </div>
        <div class="subbox">
          <h3>Transmission Switching Data</h3>
          <p>
            Restricted grid-security (CEII) info covering live line outages and switching plans that
            can trigger sudden congestion swings before Day-Ahead clears.
          </p>
        </div>
      </div>
      <p style="margin-top:10px; font-size:0.78rem; color:#8590a6;">
        Knowing what I <i>can&rsquo;t</i> see keeps expectations realistic—especially during surprise intraday swings.
        The one pro-style input that <b>is</b> free is multi-member weather ensemble forecasts, which are on deck
        to explore once this live test wraps up.
      </p>
    </div>

    <div class="card">
      <h2>How It's Built</h2>
      <p>
        Built lean with zero paid servers or proprietary data feeds—focused on understanding the market
        and testing ideas quickly.
      </p>
      <div class="grid-3">
        <div class="subbox">
          <h3>1. Market Research</h3>
          <p>
            Started on MISO's website to understand how the Minneapolis (<code>MINN.HUB</code>) Day-Ahead
            market clears and which real-world inputs—load, upwind wind, solar, outages, and weather—were
            worth testing.
          </p>
        </div>
        <div class="subbox">
          <h3>2. Python + Google Antigravity</h3>
          <p>
            Written in <b>Python</b> (using <code>pandas</code>, <code>scikit-learn</code> gradient-boosted
            trees, and <code>Plotly</code>). I used <b>Google Antigravity</b> to help build, debug, and
            iterate through the data pipeline and model tests faster.
          </p>
        </div>
        <div class="subbox">
          <h3>3. Automated Daily Run</h3>
          <p>
            Runs hands-free every morning on <b>GitHub Actions</b> before the 9:30 AM CT cutoff, pulls
            fresh public data, scores yesterday's settled trades, and updates the dashboard on <b>GitHub Pages</b>.
          </p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>In a Nutshell</h2>
      <ul class="clean">
        <li><b>What it is:</b> An end-to-end automated paper-trading desk for MISO Minnesota Day-Ahead virtuals, built from public data.</li>
        <li><b>How it's disciplined:</b> Strict no-cheating cutoffs, volatility-adjusted fees, clear risk brakes, and a high bar before any experiment touches the live stack.</li>
        <li><b>Core takeaway:</b> Wind ramps, solar swings, outages, and tight demand drive real DA&minus;RT opportunities—but staying selective and managing tail risk matters just as much as predicting direction.</li>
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
