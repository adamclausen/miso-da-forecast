"""Build the dedicated companion page `docs/models.html`.

Provides a two-tier educational breakdown of every probabilistic model, input,
execution rule, and sizing formula powering the MISO MINN.HUB paper desk:
  - Plain English (Finance / Intuition): clear analogies for a Carlson Finance grad
  - Under the Hood (True Math & Mechanics): exact equations, loss functions & code params

Also includes:
  - Real Plotly chart of the fat-tailed DA-RT spread distribution (540 OOS days)
  - Real Plotly chart of Calm vs. Volatile regime payoff (why vol-sizing works)
  - Interactive Trade Decision Simulator (drag p50, spike_prob, D-2 std)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

logger = logging.getLogger(__name__)


def _fig_html(fig: go.Figure, include_plotlyjs: str | bool = False) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config={"displayModeBar": False, "responsive": True},
    )


def _desk_layout(fig: go.Figure, height: int = 290, l: int = 58, r: int = 20, t: int = 16, b: int = 48, **extra) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#0d1118",
        font=dict(family="Inter, system-ui, sans-serif", size=11, color="#9ca3af"),
        height=height,
        autosize=True,
        margin=dict(l=l, r=r, t=t, b=b),
        xaxis=dict(gridcolor="#1e2430", zerolinecolor="#2a3140"),
        yaxis=dict(gridcolor="#1e2430", zerolinecolor="#2a3140"),
        hovermode="x unified",
        **extra,
    )
    return fig


def build_models_page(reports_dir: Path, docs_dir: Path) -> Path:
    oof_ens_path = reports_dir / "spread_oof_ens.parquet"
    oof_a_path = reports_dir / "spread_oof.parquet"
    oof_path = oof_ens_path if oof_ens_path.exists() else oof_a_path

    dart_vals = np.array([])
    regime_stats = []
    if oof_path.exists():
        e = pd.read_parquet(oof_path)
        dart_vals = e["da_rt_spread"].to_numpy(dtype=float)

        # Compute calm vs volatile regime payoff (strictly D-2 lag)
        dd = e.groupby("operating_date")["da_rt_spread"].std().reset_index().sort_values("operating_date")
        dd["l2std"] = dd["da_rt_spread"].shift(2).fillna(dd["da_rt_spread"].median())
        m = e.merge(dd[["operating_date", "l2std"]], on="operating_date", how="left")
        m["mw"] = np.where((m["spread_p50"] > 2.0) & (m["spike_prob"] < 0.15), 1.0,
                           np.where((m["spread_p50"] < -5.0) & (m["spike_prob"] < 0.15), -1.0, 0.0))
        m["pnl"] = m["mw"] * m["da_rt_spread"] - np.abs(m["mw"]) * 0.50
        act = m[m["mw"] != 0].copy()
        act["reg"] = pd.cut(act["l2std"], [0, 10, 16, 30, 9999], labels=["Calm ($0–10)", "Med-Quiet ($10–16)", "Active ($16–30)", "Volatile (>$30)"])
        for lbl, grp in act.groupby("reg", observed=False):
            regime_stats.append((str(lbl), float(grp["pnl"].mean()), float((grp["pnl"] > 0).mean() * 100), int(len(grp))))

    # Chart 1: Fat-tailed DA-RT distribution clipped to [-100, +100] so the body is readable
    fig_dist = go.Figure()
    if len(dart_vals):
        clipped = np.clip(dart_vals, -100, 100)
        fig_dist.add_trace(
            go.Histogram(
                x=clipped,
                nbinsx=80,
                marker_color="#3b82f6",
                opacity=0.82,
                name="Hours (grouped at ±$100)",
                hovertemplate="Spread: $%{x:.0f}/MWh<br>Hours: %{y}<extra></extra>",
            )
        )
        fig_dist.add_vline(
            x=float(np.median(dart_vals)),
            line_color="#10b981",
            line_width=2,
            annotation_text=f"Typical hour (Median): +${np.median(dart_vals):.2f}",
            annotation_position="top right",
            annotation_font=dict(color="#10b981", size=11),
        )
        fig_dist.add_vline(x=0, line_color="#64748b", line_dash="dot", line_width=1)
        fig_dist.add_annotation(
            x=-96, y=0.92, yref="paper", text="◀ Extreme RT spikes<br>(grouped at -$100)",
            showarrow=False, xanchor="left", font=dict(color="#f87171", size=10),
        )
        fig_dist.add_annotation(
            x=96, y=0.92, yref="paper", text="Extreme DA premiums ▶<br>(grouped at +$100)",
            showarrow=False, xanchor="right", font=dict(color="#34d399", size=10),
        )
    _desk_layout(fig_dist, height=285, xaxis_title="Actual DA − RT Spread ($/MWh)  ·  Right of $0 = INC wins, Left of $0 = INC loses", yaxis_title="Number of Hours")

    # Chart 2: Avg profit/hour by D-2 volatility regime
    fig_reg = go.Figure()
    if regime_stats:
        labels = [r[0] for r in regime_stats]
        means = [r[1] for r in regime_stats]
        colors = ["#64748b" if v < 0 else ("#10b981" if v > 5 else "#3b82f6") for v in means]
        fig_reg.add_trace(
            go.Bar(
                x=labels,
                y=means,
                marker_color=colors,
                text=[f"${v:+.2f}/MWh<br>({w:.0f}% win)" for _, v, w, _ in regime_stats],
                textposition="outside",
                textfont=dict(color="#e5e7eb", size=10),
                name="Avg Net P&L per Traded Hour",
            )
        )
        ymax = max(means) * 1.32 if max(means) > 0 else 10
        ymin = min(means) * 1.35 if min(means) < 0 else -1
        fig_reg.update_yaxes(range=[ymin, ymax])
    _desk_layout(fig_reg, height=295, xaxis_title="Prior Market Regime (D−2 Daily Spread Std Dev)", yaxis_title="Avg Net P&L ($/MWh)")

    n_total = len(dart_vals)
    n_blow_neg = int((dart_vals < -100).sum()) if n_total else 0
    n_blow_pos = int((dart_vals > 100).sum()) if n_total else 0
    worst_val = float(dart_vals.min()) if n_total else 0.0
    best_val = float(dart_vals.max()) if n_total else 0.0

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Model Guide &amp; Strategy Breakdown — Minnesota Wholesale Power</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
      background: #0b0e14; color: #e5e7eb; margin: 0; padding: 18px 20px 36px; line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
      gap: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 12px; margin-bottom: 16px;
    }}
    h1 {{ margin: 0; font-size: 1.32rem; font-weight: 600; letter-spacing: -0.01em; color: #f3f4f6; }}
    .subtitle {{ color: #9ca3af; font-size: 0.84rem; margin-top: 3px; }}
    .back-btn {{
      display: inline-block; padding: 6px 12px; border-radius: 3px;
      background: #131722; border: 1px solid #2a3140; color: #60a5fa;
      text-decoration: none; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
    }}
    .back-btn:hover {{ border-color: #60a5fa; background: #1a202c; }}
    .card {{
      background: #131722; border: 1px solid #232a36; border-radius: 3px;
      padding: 16px 18px; margin-bottom: 14px; min-width: 0; overflow: hidden;
    }}
    .card h2 {{
      margin: 0 0 10px 0; font-size: 0.88rem; font-weight: 600; color: #f3f4f6;
      text-transform: uppercase; letter-spacing: 0.05em;
      padding-bottom: 6px; border-bottom: 1px solid #1e2430;
    }}
    .card h3 {{ margin: 12px 0 6px 0; font-size: 0.9rem; font-weight: 600; color: #e5e7eb; }}
    .plain-box {{
      background: #0d1118; border-left: 3px solid #10b981; border-radius: 2px;
      padding: 11px 14px; margin: 10px 0; font-size: 0.88rem; color: #d1d5db;
    }}
    .plain-tag {{
      font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; font-weight: 600;
      color: #10b981; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px;
    }}
    details.math-box {{
      background: #0d1118; border: 1px solid #232a36; border-left: 3px solid #3b82f6;
      border-radius: 2px; padding: 9px 14px; margin: 10px 0; font-size: 0.83rem; color: #cbd5e1;
    }}
    details.math-box > summary {{
      cursor: pointer; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
      font-weight: 600; color: #60a5fa; text-transform: uppercase; letter-spacing: 0.05em;
      list-style: none;
    }}
    details.math-box > summary::-webkit-details-marker {{ display: none; }}
    details.math-box[open] > summary {{ margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #1e2430; }}
    .eq {{
      display: block; background: #080a0f; border: 1px solid #1e2430; border-radius: 3px;
      padding: 8px 12px; margin: 8px 0; font-family: 'JetBrains Mono', monospace;
      font-size: 0.8rem; color: #93c5fd; overflow-x: auto;
    }}
    .grid-3 {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px;
    }}
    .model-card {{
      background: #0d1118; border: 1px solid #232a36; border-radius: 3px; padding: 13px 14px; font-size: 0.83rem;
    }}
    .pill-a {{ color: #60a5fa; }}
    .pill-d {{ color: #10b981; }}
    .pill-c {{ color: #f59e0b; }}
    .m-head {{ font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 600; margin-bottom: 2px; }}
    .m-sub {{ font-size: 0.7rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; }}
    th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #1e2430; vertical-align: top; }}
    th {{ color: #6b7280; font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .flow {{
      display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 12px 0;
    }}
    .flow-step {{
      flex: 1 1 160px; background: #0d1118; border: 1px solid #232a36; border-radius: 3px;
      padding: 10px 12px; font-size: 0.79rem;
    }}
    .flow-step b {{ color: #f3f4f6; display: block; margin-bottom: 2px; }}
    .flow-arr {{ color: #4b5563; font-family: 'JetBrains Mono', monospace; font-size: 1rem; }}
    .sim-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 10px 0 14px;
    }}
    .sim-ctrl label {{
      display: flex; justify-content: space-between; font-size: 0.78rem; color: #d1d5db; margin-bottom: 4px;
    }}
    .sim-ctrl input[type=range] {{ width: 100%; accent-color: #3b82f6; }}
    .sim-out {{
      background: #0d1118; border: 1px solid #2a3140; border-radius: 3px;
      padding: 12px 14px; font-size: 0.86rem; display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
      justify-content: space-between;
    }}
    .badge {{
      display: inline-block; padding: 3px 9px; border-radius: 3px;
      font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 0.82rem;
    }}
    .b-inc {{ color: #10b981; background: rgba(16,185,129,0.12); border: 1px solid #10b981; }}
    .b-dec {{ color: #60a5fa; background: rgba(59,130,246,0.12); border: 1px solid #3b82f6; }}
    .b-skip {{ color: #f59e0b; background: rgba(245,158,11,0.12); border: 1px solid #f59e0b; }}
    .muted {{ color: #6b7280; font-size: 0.78rem; }}
    a.term {{
      color: #93c5fd; text-decoration: none;
      border-bottom: 1px dotted rgba(147, 197, 253, 0.55);
    }}
    a.term:hover {{ color: #bfdbfe; border-bottom-style: solid; }}
    .ctrl-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; justify-content: space-between; }}
    .mini-btn {{
      background: #131722; border: 1px solid #2a3140; color: #9ca3af; border-radius: 3px;
      padding: 4px 10px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; cursor: pointer;
    }}
    .mini-btn:hover {{ color: #f3f4f6; border-color: #3b82f6; }}
    .toc {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .toc a {{
      font-family: 'JetBrains Mono', monospace; font-size: 0.73rem; color: #9ca3af;
      background: #131722; border: 1px solid #232a36; border-radius: 3px; padding: 4px 10px;
      text-decoration: none;
    }}
    .toc a:hover {{ color: #f3f4f6; border-color: #3b82f6; }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 22px; }}
    @media (max-width: 640px) {{ .flow-arr {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>How the Models Think — Strategy &amp; Probability Guide</h1>
        <div class="subtitle">MISO <code>MINN.HUB</code> Day-Ahead Virtual Trading · Plain-English intuition first, exact math one click below</div>
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <a class="back-btn" href="./overview.html">Overview</a>
        <a class="back-btn" href="./index.html">← Live Cockpit</a>
        <a class="back-btn" href="./client.html">Client Desk</a>
        <a class="back-btn" href="./champion.html">Champion (97)</a>
        <a class="back-btn" href="./research.html">Research Lab ▸</a>
        <a class="back-btn" href="./learn.html">Study Guide ▸</a>
      </div>
    </header>

    <div class="ctrl-row">
      <div class="toc">
        <a href="#big-picture">1. Why Probabilities?</a>
        <a href="#three-layers">2. The 3 Models</a>
        <a href="#decision-engine">3. Trade Simulator</a>
        <a href="#vol-sizing">4. Volatility Sizing</a>
        <a href="#compare">5. A vs D vs Ensemble</a>
        <a href="#metrics">6. Risk Metrics &amp; Tested Ideas</a>
        <a href="#glossary">7. Math Glossary</a>
        <a href="#evolution">8. Evolution Log</a>
      </div>
      <div style="display:flex; gap:6px;">
        <button class="mini-btn" onclick="toggleAllMath(true)">Expand all math</button>
        <button class="mini-btn" onclick="toggleAllMath(false)">Collapse all</button>
      </div>
    </div>

    <!-- 1. BIG PICTURE -->
    <section class="card" id="big-picture">
      <h2>1. The Core Game: Most Hours Are Small Wins, Rare Hours Are Huge</h2>
      <div class="plain-box">
        <div class="plain-tag">What This Chart Shows</div>
        Each blue bar counts <b>how many hours</b> landed at a given spread (<code>DA − RT</code>) over our 540-day test.
        <br><br>
        <b>The takeaway:</b> Almost all hours cluster near the middle (small positive gains of +$2 to +$8/MWh, where utilities pay a slight cushion in Day-Ahead). The tall bars pinned at the far edges aren't typos—that's where we grouped every extreme <code>$100+</code> blowout so the middle stays readable. Because rare spikes are massive, one "average guess" doesn't work. That's why we predict both a <b>typical outcome</b> and a <b>separate spike alarm</b>.
      </div>
      {_fig_html(fig_dist, include_plotlyjs="cdn")}
      <div class="muted" style="margin-top:6px;">
        Across <b>{n_total:,} out-of-sample hours</b>: <b>{n_blow_neg} hours</b> dropped below <b>&minus;$100/MWh</b> (worst: <b>${worst_val:,.2f}/MWh</b> on Sep 17, 2026) and <b>{n_blow_pos} hours</b> jumped above <b>+$100/MWh</b> (best: <b>+${best_val:,.2f}/MWh</b>).
      </div>
      <details class="math-box">
        <summary>▸ Under the Hood (Exact Payoff &amp; Skewness)</summary>
        For an hourly virtual bid of signed size <code>q</code> MW (<code>q &gt; 0</code> for INC, <code>q &lt; 0</code> for DEC), net P&amp;L is:
        <code class="eq">PnL = q × (DA_LMP − RT_LMP) − |q| × fee(σ_D−2)
fee(σ_D−2) = clip($0.50 + $0.04 × max(0, σ_D−2 − $15), $0.50, $5.00)  # conservative RSG proxy</code>
        Because <code>DA − RT</code> has extreme negative skewness and fat tails (rare RT scarcity blowouts up to ~$6,450/MWh), standard mean-squared-error (MSE) regression gets dragged off-course by outliers. Splitting the problem into <b>median edge</b> (robust to outliers) and <b>tail probability</b> (built to catch outliers) matches the economics of the payoff.
      </details>
    </section>

    <!-- 2. THREE LAYERS -->
    <section class="card" id="three-layers">
      <h2>2. What P10 / P50 / P90 Mean &amp; The 3 Predictions Behind Every Hour</h2>
      <div class="plain-box">
        <div class="plain-tag">Quick Guide: What Do P10, P50, and P90 Mean?</div>
        Think of them like a weather forecast giving a <b>low</b>, <b>most likely</b>, and <b>high</b> temperature—just using probabilities instead of guesses:
      </div>
      <div class="grid-3" style="margin-bottom:14px;">
        <div class="model-card" style="border-top:2px solid #f87171;">
          <div class="m-head" style="color:#f87171;">P10 (Low End)</div>
          <div class="m-sub">10th Percentile</div>
          Only <b>10%</b> of similar hours finished <i>below</i> this number (90% came in higher). Think of it as the realistic downside mark.
        </div>
        <div class="model-card" style="border-top:2px solid #10b981;">
          <div class="m-head" style="color:#10b981;">P50 (Middle / Median)</div>
          <div class="m-sub">50th Percentile · The Coin Flip</div>
          Half the time higher, half the time lower. It's the model's calm <b>"typical hour"</b> guess—and it doesn't get fooled by one freak spike.
        </div>
        <div class="model-card" style="border-top:2px solid #60a5fa;">
          <div class="m-head" style="color:#60a5fa;">P90 (High End)</div>
          <div class="m-sub">90th Percentile</div>
          <b>90%</b> of similar hours stayed <i>below</i> this number (only 10% came in higher). Together, <b>P10 to P90</b> forms an 80% normal range.
        </div>
      </div>

      <div class="flow">
        <div class="flow-step"><b>Inputs (≤ 09:30 CT D−1)</b>Prices, load, 4-station wind, solar &amp; outages</div>
        <div class="flow-arr">→</div>
        <div class="flow-step"><b>Prediction A: <code>p50</code></b>"On a <i>typical</i> hour like this, what's the spread?"</div>
        <div class="flow-arr">+</div>
        <div class="flow-step"><b>Prediction B: <code>spike_prob</code></b>"What are the odds of a <i>$100+ blowout</i>?"</div>
        <div class="flow-arr">→</div>
        <div class="flow-step"><b>Decision &amp; Size</b><code>INC</code>, <code>DEC</code>, or <code>SKIP</code> × MW size</div>
      </div>

      <h3>Layer A — Day-Ahead Price Curve (<code>comp_resid</code>: P10 / P50 / P90)</h3>
      <div class="plain-box">
        <div class="plain-tag">Plain English</div>
        Answers: <i>"Roughly what will electricity cost tomorrow, and how wide is the normal range?"</i> Instead of guessing tomorrow's price from scratch, it forecasts <b>how much tomorrow moves compared to today</b> and draws the shaded P10–P90 band. This is shown on the dashboard for market context—it is <b>not</b> what triggers virtual trades.
      </div>
      <details class="math-box">
        <summary>▸ Under the Hood (Component Residual Quantile Regression)</summary>
        We decompose <code>DA_LMP = MEC (Energy) + MCC (Congestion) + MLC (Loss)</code> and fit separate <code>HistGradientBoostingRegressor</code> models for each component's 24-hour differenced residual:
        <code class="eq">Δy_k = y_k(t) − y_k(t − 24h) &nbsp;&nbsp;for k ∈ {{MEC, MCC, MLC}}</code>
        Predicting residuals removes the classic tree-model "ceiling" (trees cannot predict values higher than training history, which broke during the Jan 2026 polar vortex). Out-of-sample (540 days): <b>$10.32 MAE</b>, <b>81.8% P10–P90 coverage</b> (target 80%).
      </details>

      <h3>Layer B — Spread Median &amp; Range (<code>spread_p50</code>, <code>p10</code>, <code>p90</code>)</h3>
      <div class="plain-box">
        <div class="plain-tag">Plain English</div>
        This is the actual <b>trading signal</b>—trained directly on the spread we bet on (<code>DA − RT</code>). Imagine 100 past hours with similar wind, demand, and prices. Rather than taking the <i>average</i> (which gets wrecked if 1 of those 100 hours was a $2,000 freak event), <b><code>spread_p50</code> picks the middle outcome</b>. That keeps our read of normal edge steady and calm.
      </div>
      <details class="math-box">
        <summary>▸ Under the Hood (Pinball / Quantile Loss)</summary>
        Each model minimizes asymmetric quantile (pinball) loss for quantile <code>τ ∈ {{0.10, 0.50, 0.90}}</code>:
        <code class="eq">L_τ(y, ŷ) = τ·max(y − ŷ, 0) + (1 − τ)·max(ŷ − y, 0)</code>
        At <code>τ = 0.50</code>, this simplifies to <b>Mean Absolute Error (MAE)</b>—meaning a $6,000 error pulls the median prediction no harder than a $60 error in gradient magnitude. That robustness is why <code>p50</code> cleanly tracks typical hourly edge while intentionally ignoring rare spikes.
        <code class="eq"># Exact tree hyperparameters (prevents overfitting):
max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
min_samples_leaf=50, l2_regularization=10.0, max_features=0.8</code>
      </details>

      <h3>Layer C — Tail-Risk Classifier (<code>spike_prob</code>)</h3>
      <div class="plain-box">
        <div class="plain-tag">Plain English</div>
        Because <code>spread_p50</code> intentionally ignores freak storms, we run a <b>separate alarm</b> with one job: <i>"Do tomorrow's conditions look like an hour that could blow out by more than $100/MWh?"</i> Think of it like a weather app's rain chance. Whenever those odds hit <b>15% or higher</b>, it forces a <b>SKIP</b>—even if the normal spread looks tempting.
      </div>
      <details class="math-box">
        <summary>▸ Under the Hood (Binary Tail Classifier &amp; AUC)</summary>
        We train a regularized <code>HistGradientBoostingClassifier</code> using log-loss (binary cross-entropy) on the binary target:
        <code class="eq">z = 1 if |DA_LMP − RT_LMP| &gt; $100/MWh else 0
max_iter=250, learning_rate=0.05, max_leaf_nodes=25, min_samples_leaf=50, l2=10.0</code>
        The output is <code>P(z = 1 | X)</code>. Out-of-sample ROC-AUC is <b>0.829–0.835</b> (meaning ~83% of the time, it assigns a higher risk score to a real blowout hour than a calm hour). Notice it is <i>symmetric</i> (flags huge moves in either direction).
        <br><span class="muted">Note: We also tested a linear <code>LogisticRegression</code> classifier that hit 0.895 AUC—but it hurt P&amp;L ($35.7K → $19.4K) because it was <i>too</i> eager to block winning post-spike INC rebound hours! Always validate on P&amp;L/Sharpe, not AUC alone.</span>
      </details>
    </section>

    <!-- 3. INTERACTIVE DECISION SIMULATOR -->
    <section class="card" id="decision-engine">
      <h2>3. Interactive Trade Decision Simulator</h2>
      <div class="plain-box">
        <div class="plain-tag">Plain English</div>
        Drag the three sliders below to test how the models actually decide what to trade for any given hour. Notice the <b>asymmetry</b>: we only need <b>+$2.00</b> to go <code>INC</code> (the market's default wind is at our back), but we demand <b>&minus;$5.00</b> to flip <code>DEC</code> (fighting the trend).
      </div>
      <div class="sim-grid">
        <div class="sim-ctrl">
          <label><span>Predicted Spread (<code>spread_p50</code>)</span><span class="mono" id="val-p50">+$4.50</span></label>
          <input type="range" id="sl-p50" min="-15" max="25" step="0.5" value="4.5" oninput="updateSim()" />
        </div>
        <div class="sim-ctrl">
          <label><span>Spike Odds (<code>spike_prob</code>)</span><span class="mono" id="val-sp">4.0%</span></label>
          <input type="range" id="sl-sp" min="0" max="40" step="0.5" value="4" oninput="updateSim()" />
        </div>
        <div class="sim-ctrl">
          <label><span>Prior Volatility (<code>D−2</code> std)</span><span class="mono" id="val-std">$12.00</span></label>
          <input type="range" id="sl-std" min="2" max="60" step="1" value="12" oninput="updateSim()" />
        </div>
      </div>
      <div class="sim-out">
        <div>
          <span class="badge b-inc" id="sim-badge">INC (Sell DA)</span>
          <span class="mono" style="margin-left:10px; font-weight:600;" id="sim-size">Flat A/D: 1.00 MW · Ensemble: 0.60 MW</span>
        </div>
        <div class="muted" id="sim-why" style="flex:1 1 280px;">Positive expected edge (&gt; $2.00) and calm tail risk (&lt; 15%).</div>
      </div>
      <details class="math-box">
        <summary>▸ Under the Hood (Exact Decision Function)</summary>
        <code class="eq">dir = +1 (INC)  if p50 &gt; +$2.00 and spike_prob &lt; 0.15
dir = −1 (DEC)  if p50 &lt; −$5.00 and spike_prob &lt; 0.15
dir =  0 (SKIP) otherwise

flat_mw     = dir × 1.00                  # Model A &amp; Model D
ensemble_mw = dir × clip(D−2_std / $20, 0.50, 1.50)  # Ensemble (AD)</code>
      </details>
    </section>

    <!-- 4. VOLATILITY SIZING -->
    <section class="card" id="vol-sizing">
      <h2>4. Why Bet Size Changes With Market Volatility (<code>Ensemble AD</code>)</h2>
      <div class="plain-box">
        <div class="plain-tag">Plain English (Kelly / Risk-Adjusted Sizing)</div>
        Winning 67% of the time sounds identical on a calm day vs. a chaotic day—<b>until you look at the payout</b>. On calm days, our average win is tiny (~$1/MWh) while a surprise plant outage can still cost $1,000. Right after a volatile day, scared utilities pay <b>10× bigger premiums</b> (~$14/MWh). So <code>Ensemble (AD)</code> automatically trims to <b>0.50 MW</b> when markets are sleepy and scales up to <b>1.50 MW</b> when fear premiums are fat.
      </div>
      {_fig_html(fig_reg)}
      <details class="math-box">
        <summary>▸ Under the Hood (Strictly Leak-Free Scaling)</summary>
        We compute <code>D−2</code> daily spread <a class="term" href="https://www.investopedia.com/terms/s/standarddeviation.asp" target="_blank" rel="noopener">standard deviation</a> (<code>σ_D−2 = std(DA − RT)</code> on operating day <code>D − 2</code>, published 48h+ before delivery so zero <a class="term" href="https://www.investopedia.com/terms/l/lookaheadbias.asp" target="_blank" rel="noopener">look-ahead bias</a> is possible)—an approach inspired by <a class="term" href="https://www.investopedia.com/terms/k/kellycriterion.asp" target="_blank" rel="noopener">Kelly Criterion</a> / volatility-scaled sizing:
        <code class="eq">vol_mult = clip(σ_D−2 / 20.0, 0.50, 1.50)</code>
        Across our 540-day OOS test, this uses <b>less average capital</b> (<code>0.66 MW</code> vs. <code>0.70 MW</code> flat) while lifting Net P&amp;L from <b>+$35,693 → +$52,524</b>, <a class="term" href="https://www.investopedia.com/terms/s/sharperatio.asp" target="_blank" rel="noopener">Sharpe</a> from <b>2.03 → 2.26</b>, and trimming <a class="term" href="https://www.investopedia.com/terms/m/maximum-drawdown-mdd.asp" target="_blank" rel="noopener">Max Drawdown</a> from <b>&minus;$7,029 → &minus;$6,950</b>. It holds up across every cutoff tested, in 2025, 2026, and <i>without</i> Jan 2026.
      </details>
    </section>

    <!-- 5. MODEL COMPARISON -->
    <section class="card" id="compare">
      <h2>5. Model A vs. Model D vs. Ensemble (AD)</h2>
      <div class="grid-3">
        <div class="model-card" style="border-top:2px solid #3b82f6;">
          <div class="m-head pill-a">Model A (Base)</div>
          <div class="m-sub">86 features · 1.0 MW flat</div>
          <p><b>What it watches:</b> <code>MINN.HUB</code> DA/RT price history (≥48h RT lag), LRZ1/MISO load forecasts, Minneapolis weather, and <b>25 wind features</b> across 4 Upper Midwest wind-corridor stations (Fargo, Sioux Falls, Worthington, Mason City).</p>
          <p class="muted"><b>Blind spot:</b> Cannot see solar ramps or power plant outages.<br><b>540d OOS:</b> +$31,720 · Sharpe 1.83 · DD &minus;$7,018</p>
        </div>
        <div class="model-card" style="border-top:2px solid #10b981;">
          <div class="m-head pill-d">Model D (Solar+Outages)</div>
          <div class="m-sub">97 features · 1.0 MW flat</div>
          <p><b>What it adds (+11):</b> Everything in Model A, plus MISO <b>utility-scale solar forecasts &amp; 1h ramp</b>, and <b>generation outage forecasts</b> (Planned, Forced, Unplanned, Derated MW for North &amp; MISO).</p>
          <p class="muted"><b>Trade-off:</b> Spots physical supply tightness best, slightly noisier when outage reports update.<br><b>540d OOS:</b> +$36,191 · Sharpe 2.02 · DD &minus;$7,131</p>
        </div>
        <div class="model-card" style="border-top:2px solid #f59e0b;">
          <div class="m-head pill-c">Ensemble (AD · Vol-Sized)</div>
          <div class="m-sub">50% A + 50% D · 0.5–1.5 MW</div>
          <p><b>What it does:</b> Takes a straight 50/50 average of Model A's and Model D's predictions (<code>p50</code> and <code>spike_prob</code>) to cancel out single-model mistakes—then sizes by <code>D−2</code> volatility.</p>
          <p class="muted"><b>Why no B or C?</b> Adding extra wind-ratio (<code>B</code>) and lagged Henry Hub gas (<code>C</code>) models degraded Sharpe from 2.03 → 1.52.<br><b>540d OOS:</b> +$52,524 · Sharpe 2.26 · DD &minus;$6,950</p>
        </div>
      </div>
      <details class="math-box">
        <summary>▸ Under the Hood (Exact Ensemble Equations &amp; Model D's +11 Features)</summary>
        <code class="eq">p50_ens   = 0.5 × p50_A   + 0.5 × p50_D
spike_ens = 0.5 × spike_A + 0.5 × spike_D
ens_mw    = dir(p50_ens, spike_ens) × clip(σ_D−2 / 20.0, 0.50, 1.50)</code>
        <b>Exact +11 features added in Model D (from MISO <code>MOM</code>):</b>
        <ul style="margin:6px 0 0 18px; padding:0;">
          <li><b>Solar (3):</b> <code>sf_north_mw</code>, <code>sf_miso_mw</code>, <code>sf_north_ramp_1h</code></li>
          <li><b>Outages (8):</b> North &amp; MISO <code>Planned</code>, <code>Forced</code>, <code>Unplanned</code>, and <code>Derated Outages MW</code> (strictly <code>Publish Time &lt;= cutoff_utc</code>)</li>
        </ul>
      </details>
      <div style="margin-top:12px;" class="muted">
        <b>Situational layer (NOT fed into ML):</b> NWS Twin Cities alerts + FERC-mandated <b>Northern Natural Gas (NNG) Critical Notices / OFOs</b> + targeted MN/MISO/Gas headlines are summarized daily by Gemini Flash into the dashboard's <code>GREEN / AMBER / RED</code> Risk Brief for human oversight.
      </div>
    </section>

    <!-- 6. RISK METRICS, TESTED IDEAS & ANTI-LEAKAGE -->
    <section class="card" id="metrics">
      <h2>6. Performance Metrics, Rejected Experiments &amp; Anti-Leakage</h2>
      <details class="math-box" open>
        <summary>▸ How We Score Risk-Adjusted Performance (Power Trades 365 Days/Yr)</summary>
        <code class="eq">Sharpe = (mean(daily_PnL) / std(daily_PnL)) × √365
MaxDD  = min(cumulative_PnL − running_peak_PnL)
Calmar = total_PnL / |MaxDD|</code>
        <span class="muted">Note: Stock markets annualize with <code>√252</code> trading days; electricity runs 24/7/365, so we use <code>√365</code>. See <a class="term" href="https://www.investopedia.com/terms/s/sharperatio.asp" target="_blank" rel="noopener">Sharpe Ratio</a>, <a class="term" href="https://www.investopedia.com/terms/m/maximum-drawdown-mdd.asp" target="_blank" rel="noopener">Maximum Drawdown</a>, and <a class="term" href="https://www.investopedia.com/terms/c/calmarratio.asp" target="_blank" rel="noopener">Calmar Ratio</a>.</span>
      </details>

      <h3>Every Major Strategy We Tested &amp; Why We Kept or Rejected It (540 OOS Days)</h3>
      <div style="overflow-x:auto; margin-bottom:14px;">
        <table>
          <thead><tr><th>Model / Idea</th><th>Net P&amp;L</th><th>Sharpe</th><th>MaxDD</th><th>Verdict</th></tr></thead>
          <tbody>
            <tr><td><b>Ensemble (AD · Vol-Sized, DynFee)</b></td><td class="mono" style="color:#10b981;">+$44,488</td><td class="mono">1.94</td><td class="mono">&minus;$8,217</td><td><b>LIVE</b> — conservative dynamic fee</td></tr>
            <tr><td><b>Ensemble (AD · Vol-Sized, $0.50 flat)</b></td><td class="mono">+$52,524</td><td class="mono">2.26</td><td class="mono">&minus;$6,950</td><td>Reference (low flat fee)</td></tr>
            <tr><td><b>3-Hub Equal (MINN+IL+IN, DynFee)</b></td><td class="mono" style="color:#38bdf8;">+$33,716</td><td class="mono">1.65</td><td class="mono">&minus;$7,690</td><td>LIVE — diversified benchmark (no LA/MI)</td></tr>
            <tr><td>4-Hub w/ Michigan (+ MI, DynFee)</td><td class="mono">+$28,687</td><td class="mono">1.54</td><td class="mono">&minus;$8,242</td><td>Rejected — MI dragged Sharpe &amp; P&amp;L</td></tr>
            <tr><td>4-Hub w/ Louisiana (+ LA South, DynFee)</td><td class="mono">+$25,458</td><td class="mono">1.36</td><td class="mono">&minus;$7,925</td><td>Rejected — LA breakeven (+$706, 0.03 Shrp)</td></tr>
            <tr><td><b>Model D (Solar+Outages)</b></td><td class="mono">+$36,191</td><td class="mono">2.02</td><td class="mono">&minus;$7,131</td><td><b>LIVE</b> — flat 1 MW benchmark</td></tr>
            <tr><td><b>Ensemble (AD · Flat 1 MW)</b></td><td class="mono">+$35,693</td><td class="mono">2.03</td><td class="mono">&minus;$7,029</td><td>Superseded by Vol-Sized AD</td></tr>
            <tr><td><b>Model A (Base)</b></td><td class="mono">+$31,720</td><td class="mono">1.83</td><td class="mono">&minus;$7,018</td><td><b>LIVE</b> — flat 1 MW baseline</td></tr>
            <tr><td>Always INC (no filters)</td><td class="mono">+$22,338</td><td class="mono">0.90</td><td class="mono">&minus;$16,975</td><td>Benchmark line (grey)</td></tr>
            <tr><td>Old Ensemble (ABCD)</td><td class="mono">+$27,110</td><td class="mono">1.52</td><td class="mono">&minus;$10,878</td><td>Replaced — B &amp; C added noise</td></tr>
            <tr><td>B_wind_netload (solo)</td><td class="mono">+$18,258</td><td class="mono">0.88</td><td class="mono">&minus;$11,347</td><td>Rejected — hit by Sep 17 spike</td></tr>
            <tr><td>C_gas_heatrate (solo)</td><td class="mono">+$15,689</td><td class="mono">0.69</td><td class="mono">&minus;$15,594</td><td>Rejected — lagged D−2 gas noise</td></tr>
            <tr><td>4 compact gas proxies (AD + gas)</td><td class="mono">+$24,214</td><td class="mono">1.23</td><td class="mono">&minus;$14,594</td><td>Rejected — doubled MaxDD</td></tr>
            <tr><td>ILLINOIS.HUB spread (G)</td><td class="mono">+$17,458</td><td class="mono">0.81</td><td class="mono">&minus;$13,030</td><td>Rejected — missed Sep 17 spike</td></tr>
            <tr><td>Tree p50 + LogReg spike veto</td><td class="mono">+$19,437</td><td class="mono">1.50</td><td class="mono">&minus;$7,027</td><td>Rejected — blocked winning INCs</td></tr>
            <tr><td>WxStress forced DEC override</td><td class="mono">+$29,348</td><td class="mono">1.80</td><td class="mono">&minus;$7,023</td><td>Rejected — no extra edge</td></tr>
          </tbody>
        </table>
      </div>

      <h3>Anti-Leakage Checks &amp; Honest Limits</h3>
      <table>
        <thead><tr><th>Check / Limit</th><th>What It Means in Plain English</th></tr></thead>
        <tbody>
          <tr><td><b>Strict 09:30 AM CT Cutoff</b></td><td>Every forecast for tomorrow only uses data published <i>before</i> MISO's Day-Ahead bid deadline today—zero <a class="term" href="https://www.investopedia.com/terms/l/lookaheadbias.asp" target="_blank" rel="noopener">look-ahead bias</a>.</td></tr>
          <tr><td><b>48-Hour RT Lag</b></td><td>Because yesterday's Real-Time prices aren't settled when bids lock, RT/spread features are strictly shifted by &ge; 48 hours.</td></tr>
          <tr><td><b>Expanding-Window CV</b></td><td>Our 540-day backtest simulates 18 consecutive unseen months (<a class="term" href="https://en.wikipedia.org/wiki/Cross-validation_(statistics)#Time-series_cross-validation" target="_blank" rel="noopener">time-series cross-validation</a>)—each month is predicted only from earlier months.</td></tr>
          <tr><td><b>Concentrated Tail Events</b></td><td>Only ~2 years of history exist (1–2 polar vortexes). Jan 2026 alone generated over half of total profit—we always verify improvements <code>ex-Jan-2026</code> too.</td></tr>
          <tr><td><b>Paper Trading Friction</b></td><td>Assumes fills at published DA LMP with a $0.50/MWh fee. Real trading adds collateral/margin scaling during $400–$665/MWh clears and RSG charges.</td></tr>
        </tbody>
      </table>
    </section>

    <!-- 7. GLOSSARY -->
    <section class="card" id="glossary">
      <h2>7. Plain-English Glossary</h2>
      <div class="muted" style="margin-bottom:10px;">Everything you need right here—no clicking out to Wikipedia.</div>
      <table>
        <thead><tr><th style="width:24%;">Term</th><th>What It Actually Means (With a Desk Example)</th></tr></thead>
        <tbody>
          <tr><td><b>P10 / P50 / P90</b></td><td>Low, middle, and high percentile forecasts. <b>P10</b> = only 10% finish lower; <b>P50</b> = the middle "typical" outcome; <b>P90</b> = only 10% finish higher. Together, P10 to P90 is the shaded 80% normal range.</td></tr>
          <tr><td><b>LMP (MEC + MCC + MLC)</b></td><td>The total wholesale price of electricity at a specific hub, split into three pieces: <b>Energy</b> (base cost to make power), <b>Congestion</b> (traffic jams on transmission lines), and <b>Losses</b> (power lost as heat on wires).</td></tr>
          <tr><td><b>Spread (DA &minus; RT)</b></td><td>Day-Ahead price minus Real-Time price for the same hour. Positive means DA was more expensive than RT (so an <b>INC</b> makes money); negative means RT ran hotter than DA (so a <b>DEC</b> makes money).</td></tr>
          <tr><td><b>Fat Tails &amp; Skewness</b></td><td>Most days look calm and predictable, but rare events (like a cold snap or plant trip) cause massive, lopsided swings—far bigger than a normal bell curve expects. That's why avoiding one bad hour can matter as much as winning 20 normal ones.</td></tr>
          <tr><td><b>Gradient-Boosted Trees</b></td><td>The core ML engine. Instead of one giant formula, it trains hundreds of small decision trees in sequence—each new tree focuses on fixing the mistakes made by the previous ones.</td></tr>
          <tr><td><b>Quantile / Pinball Loss</b></td><td>The scoring rule used to train P10/P50/P90 models. For P50 (the median), a $6,000 freak error doesn't pull the prediction way off course like a normal average would—keeping typical-hour forecasts steady.</td></tr>
          <tr><td><b>MAE vs. MSE</b></td><td>Two ways to measure forecast error. <b>MAE</b> (Mean Absolute Error) treats every dollar off equally—if you're off by $10, it counts as 10. <b>MSE</b> squares errors, so one huge spike dominates everything. We report MAE ($10.32/MWh) because power prices spike.</td></tr>
          <tr><td><b>Log-Loss</b></td><td>How we grade the spike alarm (0%–100% odds). Being confident and wrong (saying "2% spike risk" right before a $500 blowout) gets penalized heavily, pushing the model to stay honest about uncertainty.</td></tr>
          <tr><td><b>ROC-AUC</b></td><td>A 0.5-to-1.0 scorecard for how well the spike alarm separates stormy hours from calm ones. 0.50 is a coin flip; 1.00 is perfect. Ours sits around <b>0.83</b>—meaning ~83% of the time it gives a real spike hour a higher warning score than a normal hour.</td></tr>
          <tr><td><b>Sharpe Ratio</b></td><td>Profit earned per unit of daily ups and downs—higher means a smoother, more reliable ride. We annualize with <code>&radic;365</code> (not 252 like stocks) because power trades every single day of the year.</td></tr>
          <tr><td><b>Maximum Drawdown</b></td><td>The biggest drop from a portfolio peak to its lowest point before recovering. It answers the gut-check question: <i>"What's the worst losing stretch I would have had to sit through?"</i> (Ensemble AD: &minus;$8,217 under dynamic fees).</td></tr>
          <tr><td><b>Calmar Ratio</b></td><td>Total profit divided by Max Drawdown. If a strategy made $44K and its worst dip was $8.2K, its Calmar is <b>5.41</b>—a quick way to compare reward against worst-case pain.</td></tr>
          <tr><td><b>Overfitting</b></td><td>When a model essentially memorizes random noise in past data instead of learning real patterns. It looks amazing in a backtest and falls apart live—which is why we limit tree complexity and test ideas strictly on unseen months.</td></tr>
          <tr><td><b>Vol-Scaled Sizing</b></td><td>Adjusting bet size based on recent market choppiness (D&minus;2 spread volatility). Calm weeks = smaller bets (0.5 MW) since profits are thin; active weeks = larger bets (up to 1.5 MW) when fear premiums are fatter.</td></tr>
          <tr><td><b>Look-Ahead Bias</b></td><td>Accidentally letting future information sneak into a past test (for example, using yesterday's RT price before it actually settled). Our strict 9:30 AM CT cutoff and 48-hour RT lag block this completely.</td></tr>
          <tr><td><b>Ensemble Averaging</b></td><td>Combining two slightly different models (50% Model A + 50% Model D) so when one model has a blind spot or makes a bad call, the other helps balance it out.</td></tr>
          <tr><td><b>Residual / Differencing</b></td><td>Forecasting <i>how much tomorrow changes from today</i> rather than guessing the raw price from scratch. That lets tree models handle record-high cold-snap prices they've never seen before.</td></tr>
        </tbody>
      </table>
    </section>

    <!-- 8. MODEL EVOLUTION LOG -->
    <section class="card" id="evolution">
      <h2>8. Model Evolution &amp; Gains Log (Dec 2026)</h2>
      <div class="plain-box">
        <div class="plain-tag">Why We Keep This Log</div>
        Every change promoted to the live desk has to beat the previous baseline out-of-sample (540 unseen days, leak-free cutoff). Here's the exact timeline of what we changed, where our gains actually came from, and what we tested and dropped.
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Iteration</th><th>Change Made</th><th>Measured Impact (OOS)</th><th>Status</th></tr></thead>
          <tbody>
            <tr>
              <td class="mono"><b>v1</b></td>
              <td><b>Base DA + Spread Models (`Model A`)</b><br><span class="muted">Residual LMP curve (<code>comp_resid</code>) + quantile <code>p50</code> + symmetric tail classifier</span></td>
              <td>DA MAE <b>$14.76 → $10.32</b> · <code>+$31,720</code> flat (Sharpe 1.83, DD &minus;$7,018) vs. Always INC <code>+$22,338</code></td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v2</b></td>
              <td><b>Added Selective <code>DEC</code> (`&lt; −$5.00`)</b><br><span class="muted">Allows flipping long DA when calm spread is strongly negative</span></td>
              <td>Cut MaxDD <b>34%</b> (<code>−$10,574 → −$7,018</code>) · drove <code>+$12.8K</code> swing on Jan 24, 2026</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v3</b></td>
              <td><b>Added `Model D` (Solar + Outages)</b><br><span class="muted">+11 MISO <code>MOM</code> solar &amp; planned/forced/unplanned/derated outage features</span></td>
              <td>Flat P&amp;L <b>+$31.7K → +$36.2K</b> · Sharpe <b>1.83 → 2.02</b> · AUC 0.834</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v4</b></td>
              <td><b>Replaced `ABCD` with `Ensemble (AD)` (50/50)</b><br><span class="muted">Dropped noisy <code>B_wind_netload</code> &amp; <code>C_gas_heatrate</code> sub-models</span></td>
              <td>Flat P&amp;L <b>+$27.1K → +$35.7K</b> · Sharpe <b>1.52 → 2.03</b> · MaxDD <b>&minus;35%</b> (<code>−$10.9K → −$7.0K</code>)</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v5</b></td>
              <td><b>Added `D−2` Vol-Tiered Sizing (`0.5–1.5 MW`)</b><br><span class="muted"><code>clip(σ_D−2 / $20, 0.50, 1.50)</code> on Ensemble (AD) only</span></td>
              <td>Flat P&amp;L <b>+$35.7K → +$52.5K</b> (+47%) · Sharpe <b>2.03 → 2.26</b> · less avg MW (0.66 vs 0.70)</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v6</b></td>
              <td><b>Upgraded to Dynamic Vol-Fee (`$0.50–$5.00/MWh`)</b><br><span class="muted">Conservative RSG/uplift proxy tied to <code>D−2</code> volatility</span></td>
              <td>Tripled fee drag (<code>$4.3K → $12.3K</code>) · honest Ensemble AD baseline: <b>+$44,488</b> (1.94 Shrp, DD &minus;$8,217)</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v7</b></td>
              <td><b>Added NNG Critical Notices / OFOs + Risk Brief</b><br><span class="muted">Free FERC-mandated JSON API fed into Gemini daily risk brief</span></td>
              <td>Real-time MN pipeline/Carlton OFO visibility · zero ML overfitting risk</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v8</b></td>
              <td><b>Added `3-Hub Equal` Benchmark (`MINN + IL + IN`)</b><br><span class="muted">Dropped <code>LOUISIANA</code> (+$706) &amp; <code>MICHIGAN</code> (+$13.6K); fixed D+1 NaN bug &amp; deduplicated MISO ingest</span></td>
              <td><b>+$33,716</b> (1.65 Shrp, DD <b>&minus;$7,690</b> vs. MINN &minus;$8,217) · live diversified sleeve</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>v9</b></td>
              <td><b>Added `−$5,000` Drawdown Brake (`0.5×` size)</b><br><span class="muted">Validated via 10,000-trial Block-Bootstrap Monte Carlo (kept offline)</span></td>
              <td>Cuts <code>P(DD &lt; −$10K)</code> <b>24% → 10%</b> · worst 5% 18-mo DD <b>−$16.6K → −$11.9K</b> (−28%)</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
            <tr>
              <td class="mono"><b>Ops</b></td>
              <td><b>Cron moved to off-peak `12:17 UTC` (`6:17 AM CST`)</b><br><span class="muted">Beat GitHub Actions top-of-the-hour schedule queue</span></td>
              <td>3+ hr buffer before MISO's 9:30 AM CT Day-Ahead bid cutoff</td>
              <td><span class="badge b-inc" style="font-size:0.68rem;">LIVE</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <footer>
      <a href="./index.html" style="color:#60a5fa; text-decoration:none;">← Return to Live Dashboard</a> · Paper trading only · Public MISO, Open-Meteo, NNG &amp; FRED data
    </footer>
  </div>

  <script>
    function updateSim() {{
      const p50 = parseFloat(document.getElementById('sl-p50').value);
      const sp = parseFloat(document.getElementById('sl-sp').value);
      const std = parseFloat(document.getElementById('sl-std').value);
      document.getElementById('val-p50').textContent = (p50 >= 0 ? '+$' : '-$') + Math.abs(p50).toFixed(2);
      document.getElementById('val-sp').textContent = sp.toFixed(1) + '%';
      document.getElementById('val-std').textContent = '$' + std.toFixed(2);

      const badge = document.getElementById('sim-badge');
      const sz = document.getElementById('sim-size');
      const why = document.getElementById('sim-why');
      const mult = Math.max(0.5, Math.min(1.5, std / 20.0));

      if (sp >= 15.0) {{
        badge.className = 'badge b-skip';
        badge.textContent = 'SKIP (Tail Veto)';
        sz.textContent = '0.00 MW across all 3 models';
        why.textContent = 'Spike risk (' + sp.toFixed(1) + '%) hit the 15% safety brake — sit out regardless of spread.';
      }} else if (p50 > 2.0) {{
        badge.className = 'badge b-inc';
        badge.textContent = 'INC (Sell DA)';
        sz.textContent = 'Flat A/D: 1.00 MW · Ensemble: ' + mult.toFixed(2) + ' MW';
        why.textContent = 'Positive edge (+$' + p50.toFixed(2) + ' > $2.00) & calm tail risk (' + sp.toFixed(1) + '% < 15%). Ensemble scales by D−2 std / $20.';
      }} else if (p50 < -5.0) {{
        badge.className = 'badge b-dec';
        badge.textContent = 'DEC (Buy DA)';
        sz.textContent = 'Flat A/D: 1.00 MW · Ensemble: ' + mult.toFixed(2) + ' MW';
        why.textContent = 'Strong negative edge (-$' + Math.abs(p50).toFixed(2) + ' < -$5.00) clears the higher reversal hurdle & tail risk is calm.';
      }} else {{
        badge.className = 'badge b-skip';
        badge.textContent = 'SKIP (No Edge)';
        sz.textContent = '0.00 MW across all 3 models';
        why.textContent = 'Spread sits inside the dead zone (-$5.00 to +$2.00) — not enough margin over fees & noise.';
      }}
    }}
    function toggleAllMath(openState) {{
      document.querySelectorAll('details.math-box').forEach(function(d) {{ d.open = openState; }});
    }}
    updateSim();
    window.addEventListener('load', function() {{
      if (window.Plotly) {{
        document.querySelectorAll('.plotly-graph-div').forEach(function(el) {{ Plotly.Plots.resize(el); }});
      }}
    }});
  </script>
</body>
</html>
"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "models.html"
    out.write_text(html)
    logger.info("Built dedicated Model Strategy & Math Guide -> %s", out)
    return out
