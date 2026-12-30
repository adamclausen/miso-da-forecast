"""Build the dedicated Research Lab companion page `docs/research.html`.

Isolates historical backtest curves, 3-Hub apples-to-apples diversification,
diagnostic charts, offline experiment A/B scorecards (`reports/experiments/*.json`),
and rejected ideas away from the daily production cockpit (`docs/index.html`).
"""

from __future__ import annotations

import html as html_lib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")
DOCS_DIR = Path("docs")
STARTING_CAPITAL = 100_000.0


def _fig_html(fig: go.Figure, include_plotlyjs: str | bool = False) -> str:
    return pio.to_html(
        fig,
        include_plotlyjs=include_plotlyjs,
        full_html=False,
        config={"responsive": True, "displayModeBar": False},
    )


def _desk_layout(
    fig: go.Figure,
    height: int = 330,
    b: int = 74,
    l: int = 64,
    r: int = 20,
    yaxis_title: str = "",
    xaxis_title: str = "",
) -> None:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        height=height,
        autosize=True,
        font=dict(family="Inter, -apple-system, sans-serif", size=11, color="#9ca3af"),
        margin=dict(l=l, r=r, t=22, b=b),
        legend=dict(orientation="h", y=-0.24, x=0, font=dict(size=10, color="#cbd5e1"), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#1f2533", zerolinecolor="#2a3140", title=xaxis_title),
        yaxis=dict(gridcolor="#1f2533", zerolinecolor="#2a3140", title=yaxis_title),
        hovermode="x unified",
    )


def _dynamic_fee_arr(oof: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (l2std, dynamic_fee_mwh) strictly from D-2 realized DA-RT spread std."""
    dd = oof.groupby("operating_date")["da_rt_spread"].std().reset_index().sort_values("operating_date")
    dd["l2std"] = dd["da_rt_spread"].shift(2).fillna(dd["da_rt_spread"].median())
    merged = oof[["operating_date"]].merge(dd[["operating_date", "l2std"]], on="operating_date", how="left")
    l2std = merged["l2std"].to_numpy(dtype=float)
    fee = np.clip(0.50 + 0.04 * np.maximum(0.0, l2std - 15.0), 0.50, 5.00)
    return l2std, fee


def _compute_equity_series(oof: pd.DataFrame, mw: np.ndarray, fee_arr: np.ndarray | float = 0.50) -> pd.Series:
    net = mw * oof["da_rt_spread"].to_numpy(dtype=float) - np.abs(mw) * fee_arr
    daily = pd.DataFrame({"operating_date": oof["operating_date"], "net": net}).groupby("operating_date", sort=True)["net"].sum()
    return STARTING_CAPITAL + daily.cumsum()


def _stats_from_eq(eq: pd.Series) -> tuple[float, float, float]:
    daily = eq.diff().fillna(eq.iloc[0] - STARTING_CAPITAL)
    net = float(eq.iloc[-1] - STARTING_CAPITAL)
    sd = float(daily.std(ddof=0))
    sharpe = float((daily.mean() / sd) * np.sqrt(365.0)) if sd > 0 else 0.0
    mdd = float((eq - eq.cummax()).min())
    return net, sharpe, mdd


def _active_mw(df_oof: pd.DataFrame) -> np.ndarray:
    p = df_oof["spread_p50"].to_numpy(dtype=float)
    s = df_oof["spike_prob"].to_numpy(dtype=float)
    return np.where((p > 2.0) & (s < 0.15), 1.0, np.where((p < -5.0) & (s < 0.15), -1.0, 0.0))


def _load_experiments_html(reports_dir: Path) -> tuple[str, int]:
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(exp_dir.glob("*.json"))
    if not files:
        empty_html = """
        <div class="meta" style="margin-bottom:10px;">
          Drop any offline experiment summary JSON into <code>reports/experiments/</code> and it will render automatically here—keeping production untouched until promoted.
        </div>
        <div class="scroll-x">
          <table>
            <thead><tr><th>Queued Research Track</th><th>Data Cost</th><th>Hypothesis</th><th>Status</th></tr></thead>
            <tbody>
              <tr>
                <td><b>Two-Sided Directional Spike Classifiers</b></td>
                <td class="mono">$0 (Existing)</td>
                <td>Split symmetric <code>|DART| &gt; $100</code> into scarcity (<code>RT&minus;DA &gt; $100</code>) vs. fear (<code>DA&minus;RT &gt; $100</code>) probabilities.</td>
                <td><span class="badge b-queue">Queued</span></td>
              </tr>
              <tr>
                <td><b>GFS vs. ECMWF Weather Disagreement</b></td>
                <td class="mono">$0 (Open-Meteo)</td>
                <td>Use inter-model temperature &amp; wind forecast spread as a live tail-risk proxy before DA clearing.</td>
                <td><span class="badge b-queue">Queued</span></td>
              </tr>
              <tr>
                <td><b>SPP North Hub / MISO&ndash;SPP Seam</b></td>
                <td class="mono">$0 (Public ISO)</td>
                <td>Test west-to-east seam price signals adjacent to <code>MINN.HUB</code> (separate research track).</td>
                <td><span class="badge b-queue">Queued</span></td>
              </tr>
              <tr>
                <td><b>EIA Weekly NG Storage + Binding Constraints</b></td>
                <td class="mono">$0 (Public)</td>
                <td>Screen whether weekly storage surprises or MISO shadow prices improve winter tail calibration.</td>
                <td><span class="badge b-queue">Queued</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        """
        return empty_html, 0

    rows = []
    champ_net, champ_sh, champ_mdd = 44488.0, 1.94, -8217.0
    champ_calmar = champ_net / abs(champ_mdd)
    for f in files:
        try:
            rec = json.loads(f.read_text())
        except Exception:
            continue
        name = html_lib.escape(str(rec.get("name", f.stem)))
        status = str(rec.get("status", "tested")).lower()
        b_cls = "b-pass" if status == "promoted" else ("b-fail" if status == "rejected" else "b-queue")
        pnl = rec.get("net_pnl")
        pnl_s = f"${float(pnl):+,.0f}" if isinstance(pnl, (int, float)) else "—"
        sharpe = rec.get("sharpe")
        sh_s = f"{float(sharpe):.2f}" if isinstance(sharpe, (int, float)) else "—"
        mdd = rec.get("max_dd")
        mdd_s = f"${float(mdd):+,.0f}" if isinstance(mdd, (int, float)) else "—"
        calmar_s = "—"
        gate_eval = "—"
        if isinstance(pnl, (int, float)) and isinstance(sharpe, (int, float)) and isinstance(mdd, (int, float)) and float(mdd) < 0:
            cal = float(pnl) / abs(float(mdd))
            calmar_s = f"{cal:.2f}"
            d_pnl_pct = ((float(pnl) - champ_net) / champ_net) * 100.0
            d_sh = float(sharpe) - champ_sh
            if d_pnl_pct >= 0 and d_sh >= 0:
                gate_eval = "<span style='color:#34d399;'>Beats both</span>"
            elif d_pnl_pct < 0 and d_sh > 0:
                ratio = d_sh / abs(d_pnl_pct)
                ok = ratio >= 0.10 and float(sharpe) >= 2.00
                col = "#34d399" if ok else "#f87171"
                gate_eval = f"<span style='color:{col};'>{ratio:+.3f} Sh/1%</span>"
            else:
                gate_eval = "<span style='color:#f87171;'>Worse risk/ret</span>"
        notes = html_lib.escape(str(rec.get("notes", "")))
        rows.append(
            f"<tr><td><b>{name}</b><div class='meta'>{notes}</div></td>"
            f"<td class='mono'>{pnl_s}</td>"
            f"<td class='mono'>{sh_s}</td>"
            f"<td class='mono'>{mdd_s}</td>"
            f"<td class='mono'>{calmar_s}</td>"
            f"<td class='mono'>{gate_eval}</td>"
            f"<td><span class='badge {b_cls}'>{html_lib.escape(status.title())}</span></td></tr>"
        )
    table_html = (
        "<div class='scroll-x'><table>"
        "<thead><tr><th>Experiment</th><th>540d Net P&amp;L</th><th>Sharpe</th><th>MaxDD</th><th>Calmar</th><th>Efficiency</th><th>Gate</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
    return table_html, len(rows)


def build_research_page(reports_dir: Path = REPORTS_DIR, docs_dir: Path = DOCS_DIR) -> Path:
    oof_path = reports_dir / "spread_oof.parquet"
    oof_d_path = reports_dir / "spread_oof_d.parquet"
    oof_ens_path = reports_dir / "spread_oof_ens.parquet"
    mm_path = reports_dir / "model_metrics.json"
    fc_dir = reports_dir / "daily_forecasts"

    oof = pd.read_parquet(oof_path)
    mm = json.loads(mm_path.read_text()) if mm_path.exists() else {}

    # Chart 1: 540d OOS Backtest Equity Curve (Dynamic Vol-Fee)
    _, dyn_fee_a = _dynamic_fee_arr(oof)
    eq_always = _compute_equity_series(oof, np.ones(len(oof)), dyn_fee_a)
    eq_a = _compute_equity_series(oof, _active_mw(oof), dyn_fee_a)

    fig_eq = go.Figure()
    traces: list[tuple[pd.Series, str, str, float]] = [
        (eq_a, f"Model A (Base) [${eq_a.iloc[-1]:,.0f}]", "#3b82f6", 2.2),
    ]
    champ_eq = eq_a
    if oof_d_path.exists():
        oof_d = pd.read_parquet(oof_d_path)
        _, dyn_fee_d = _dynamic_fee_arr(oof_d)
        eq_d = _compute_equity_series(oof_d, _active_mw(oof_d), dyn_fee_d)
        traces.insert(0, (eq_d, f"Model D (Solar+Outages) [${eq_d.iloc[-1]:,.0f}]", "#10b981", 2.4))
    if oof_ens_path.exists():
        oof_ens = pd.read_parquet(oof_ens_path)
        l2std_e, dyn_fee_e = _dynamic_fee_arr(oof_ens)
        vol_mult_oof = np.clip(l2std_e / 20.0, 0.5, 1.5)
        eq_ens = _compute_equity_series(oof_ens, _active_mw(oof_ens) * vol_mult_oof, dyn_fee_e)
        traces.append((eq_ens, f"Ensemble (AD · Vol-Sized) [${eq_ens.iloc[-1]:,.0f}]", "#f59e0b", 2.6))
        champ_eq = eq_ens
    traces.append((eq_always, f"Always INC Benchmark [${eq_always.iloc[-1]:,.0f}]", "#94a3b8", 1.4))

    for eq, lbl, color, lw in traces:
        fig_eq.add_trace(go.Scatter(x=pd.to_datetime(eq.index), y=eq.values, mode="lines", name=lbl, line=dict(color=color, width=lw)))
    fig_eq.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="#475569")
    _desk_layout(fig_eq, height=345, b=88, l=68, yaxis_title="Account Equity ($)", xaxis_title="Operating Date")

    champ_net, champ_sharpe, champ_mdd = _stats_from_eq(champ_eq)
    always_net, always_sharpe, always_mdd = _stats_from_eq(eq_always)

    # Chart 2: Apples-to-Apples MINN.HUB vs 3-Hub Equal
    p4_apples_path = reports_dir / "portfolio_4hub_apples_daily.parquet"
    p4_path = p4_apples_path if p4_apples_path.exists() else (reports_dir / "portfolio_4hub_daily.parquet")
    p4_log_path = reports_dir / "portfolio_4hub_log.parquet"
    p4_net, p4_sharpe, p4_mdd = 0.0, 0.0, 0.0
    p4_card_html = ""
    if p4_path.exists():
        p4 = pd.read_parquet(p4_path).sort_values("operating_date")
        dt4 = pd.to_datetime(p4["operating_date"])
        fig_p4 = go.Figure()
        eq3_series = (
            p4[["MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB"]].mean(axis=1)
            if all(h in p4.columns for h in ("MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB"))
            else p4.get("PORTFOLIO_4HUB_EQ")
        )
        if "MINN.HUB" in p4.columns:
            eq_mn = STARTING_CAPITAL + p4["MINN.HUB"].cumsum()
            fig_p4.add_trace(go.Scatter(x=dt4, y=eq_mn.values, mode="lines", name=f"MINN.HUB Only (Ensemble AD · 1 MW) [${eq_mn.iloc[-1]:,.0f}]", line=dict(color="#3b82f6", width=2.4)))
        if eq3_series is not None:
            eq3 = STARTING_CAPITAL + eq3_series.cumsum()
            p4_net, p4_sharpe, p4_mdd = _stats_from_eq(eq3)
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
                    f"<div class='meta' style='margin:10px 0 6px;'><b>Latest 3-Hub Breakdown ({latest_p4_d}, Equal-weight 33.3% each, Dynamic Vol-Fee):</b></div>"
                    "<div class='scroll-x'><table><thead><tr><th>Hub</th><th>Status</th><th>Weight</th><th>Active Hrs</th><th>Dyn Fee</th><th>Est. P&amp;L</th><th>Actual P&amp;L</th></tr></thead>"
                    f"<tbody>{''.join(rows_p4)}</tbody></table></div>"
                )
        p4_card_html = (
            "<div class='card'>"
            "<h3>Apples-to-Apples: MINN.HUB Only vs. 3-Hub Equal (MINN + IL + IN · 1 MW Total, Dynamic Vol-Fee)</h3>"
            "<div class='meta' style='margin-bottom:8px;'>Same <b>Ensemble (AD · Vol-Sized)</b> engine on every hub with local weather, load, solar &amp; outages. "
            f"3-Hub trims MaxDD from <b>${champ_mdd:+,.0f}</b> to <b>${p4_mdd:+,.0f}</b> while giving up <b>${champ_net - p4_net:,.0f}</b> in P&amp;L (Sharpe <b>{p4_sharpe:.2f}</b> vs. <b>{champ_sharpe:.2f}</b>).</div>"
            + _fig_html(fig_p4)
            + p4_live_html
            + "</div>"
        )

    # Chart 3: Latest LMP Components (MEC + MCC + MLC)
    fc_files = sorted(fc_dir.glob("*.csv")) if fc_dir.exists() else []
    fc = pd.read_csv(fc_files[-1]) if fc_files else pd.DataFrame()
    fig_comp = go.Figure()
    if not fc.empty and {"est_he", "pred_mec_p50", "pred_mcc_p50", "pred_mlc_p50"}.issubset(fc.columns):
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mec_p50"], name="Energy (MEC)", marker_color="#3b82f6"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mcc_p50"], name="Congestion (MCC)", marker_color="#f59e0b"))
        fig_comp.add_trace(go.Bar(x=fc["est_he"], y=fc["pred_mlc_p50"], name="Loss (MLC)", marker_color="#a855f7"))
    _desk_layout(fig_comp, height=290, b=76, yaxis_title="$/MWh", xaxis_title="Hour Ending (Fixed EST)")
    fig_comp.update_layout(barmode="relative")

    # Chart 4: Walk-Forward Seasonal DA MAE
    seasons = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"]
    fig_seas = go.Figure()
    if mm.get("by_season"):
        for key, lbl, color in [
            ("naive_d1", "Naive D-1", "#64748b"),
            ("direct_resid", "Direct Residual", "#10b981"),
            ("comp_resid", "Comp Residual", "#3b82f6"),
        ]:
            vals = [mm["by_season"].get(key, {}).get(s, {}).get("mae", None) for s in seasons]
            fig_seas.add_trace(go.Bar(x=seasons, y=vals, name=lbl, marker_color=color))
    _desk_layout(fig_seas, height=290, b=72, yaxis_title="MAE ($/MWh)")
    fig_seas.update_layout(barmode="group")

    exp_html, exp_count = _load_experiments_html(reports_dir)
    updated_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Research Lab — MISO MINN.HUB Virtual Trading</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: #0c0e14; color: #e5e7eb;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13px; line-height: 1.45;
    }}
    .wrap {{ max-width: 1320px; margin: 0 auto; padding: 14px 18px 28px; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
      gap: 10px; border-bottom: 1px solid #1e2430; padding-bottom: 8px; margin-bottom: 10px;
    }}
    h1 {{ font-size: 1.05rem; margin: 0; font-weight: 700; color: #f3f4f6; letter-spacing: -0.01em; }}
    .meta {{ color: #788296; font-size: 0.76rem; }}
    .nav-strip {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
      padding: 6px 12px; margin-bottom: 12px; background: #111520;
      border: 1px solid #1e2430; border-radius: 4px; font-size: 0.74rem; color: #9ca3af;
    }}
    .nav-strip a {{ color: #9ca3af; text-decoration: none; font-weight: 500; padding: 2px 6px; border-radius: 3px; }}
    .nav-strip a:hover {{ color: #f3f4f6; background: #1a2130; }}
    .nav-strip a.active {{ color: #60a5fa; background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.35); font-weight: 600; }}
    .gate-banner {{
      background: #131826; border: 1px solid #263147; border-left: 3px solid #f59e0b;
      border-radius: 4px; padding: 10px 14px; margin-bottom: 12px; font-size: 0.8rem; color: #cbd5e1;
    }}
    .gate-banner b {{ color: #f3f4f6; }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px; margin-bottom: 12px;
    }}
    .kpi {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px; padding: 11px 13px;
    }}
    .kpi .label {{ font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: #788296; margin-bottom: 3px; }}
    .kpi .value {{ font-family: 'JetBrains Mono', monospace; font-size: 1.18rem; font-weight: 600; color: #f3f4f6; }}
    .kpi .sub {{ font-size: 0.72rem; color: #6b7280; margin-top: 2px; }}
    .card {{
      background: #131722; border: 1px solid #1e2430; border-radius: 4px;
      padding: 14px 16px; margin-bottom: 12px;
    }}
    .card h3 {{ margin: 0 0 8px 0; font-size: 0.9rem; font-weight: 600; color: #f3f4f6; }}
    .scroll-x {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.79rem; }}
    th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #1b2230; vertical-align: top; }}
    th {{ color: #788296; font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }}
    .badge {{ display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 0.68rem; font-weight: 600; font-family: 'JetBrains Mono', monospace; }}
    .b-queue {{ color: #93c5fd; background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.3); }}
    .b-pass {{ color: #34d399; background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.35); }}
    .b-fail {{ color: #f87171; background: rgba(239,68,68,0.1); border: 1px solid rgba(239,68,68,0.3); }}
    .st-badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 0.68rem; font-family: 'JetBrains Mono', monospace; }}
    .st-settled {{ color: #34d399; background: rgba(16,185,129,0.1); }}
    .st-live {{ color: #fbbf24; background: rgba(245,158,11,0.12); }}
    .st-pre {{ color: #93c5fd; background: rgba(59,130,246,0.12); }}
    .pos {{ color: #10b981; font-weight: 600; }}
    .neg {{ color: #ef4444; font-weight: 600; }}
    .diag-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }}
    footer {{ color: #4b5563; font-size: 0.72rem; text-align: center; margin-top: 16px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Research Lab — Backtests, Diversification &amp; Sandbox Experiments</h1>
        <div class="meta" style="margin-top:2px;">Offline A/B testing arena · Production cockpit stays isolated on <code>index.html</code></div>
      </div>
      <div class="meta mono">UPD {updated_utc}</div>
    </header>

    <div class="nav-strip mono">
      <a href="./overview.html">Overview</a>
      <a href="./index.html">Live Cockpit</a>
      <a href="./client.html">Client Desk</a>
      <a href="./champion.html">Champion (97)</a>
      <a class="active" href="./research.html">Research Lab</a>
      <a href="./models.html">Model Guide &amp; Math</a>
      <a href="./learn.html">Study Guide</a>
      <a href="./models.html#evolution">Changelog ▸</a>
      <span style="margin-left:auto; color:#6b7280;">ISOLATION: <b style="color:#34d399;">ON</b></span>
    </div>

    <div class="gate-banner">
      <b>Promotion Gate &amp; Efficiency Standard:</b> All tests run 540d walk-forward, leak-free (<code>&le; D&minus;1 09:30 CT</code>), Dynamic Vol-Fee (<code>$0.50&ndash;$5.00/MWh</code>).
      To beat our champion <b>Ensemble (AD &middot; Vol-Sized)</b> (<b>+${champ_net:,.0f}</b>, Sharpe <b>{champ_sharpe:.2f}</b>, MaxDD <b>${champ_mdd:+,.0f}</b>, Calmar <b>{champ_net/abs(champ_mdd):.2f}</b>),
      a candidate must either <b>beat both P&amp;L and Sharpe</b>, OR pass the risk-reduction hurdle: <b>Sharpe &ge; 2.00</b> <u>and</u> <b>&ge; +0.10 Sharpe per 1% drop in Net P&amp;L</b>.
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="label">Champion Benchmark (540d)</div>
        <div class="value">${STARTING_CAPITAL + champ_net:,.0f}</div>
        <div class="sub">Ensemble (AD &middot; Vol-Sized) &middot; Sharpe {champ_sharpe:.2f} &middot; DD ${champ_mdd:+,.0f}</div>
      </div>
      <div class="kpi">
        <div class="label">3-Hub Equal Sleeve (540d)</div>
        <div class="value">${STARTING_CAPITAL + p4_net:,.0f}</div>
        <div class="sub">MINN + IL + IN &middot; Sharpe {p4_sharpe:.2f} &middot; DD ${p4_mdd:+,.0f}</div>
      </div>
      <div class="kpi">
        <div class="label">Always INC Baseline (540d)</div>
        <div class="value">${STARTING_CAPITAL + always_net:,.0f}</div>
        <div class="sub">Unfiltered 1 MW &middot; Sharpe {always_sharpe:.2f} &middot; DD ${always_mdd:+,.0f}</div>
      </div>
      <div class="kpi">
        <div class="label">Sandbox Experiment Feed</div>
        <div class="value">{exp_count} logged</div>
        <div class="sub">Source: <code>reports/experiments/*.json</code></div>
      </div>
    </div>

    <div class="card">
      <h3>$100,000 Paper Account Backtest — Cumulative Equity (540 OOS Days, Dynamic Vol-Fee $0.50&ndash;$5.00/MWh)</h3>
      {_fig_html(fig_eq, include_plotlyjs="cdn")}
    </div>

    {p4_card_html}

    <div class="card">
      <h3>Sandbox Experiments Queue &amp; Results</h3>
      {exp_html}
    </div>

    <div class="diag-grid">
      <div class="card">
        <h3>Predicted LMP Components (Latest Forecast: MEC + MCC + MLC)</h3>
        {_fig_html(fig_comp)}
      </div>
      <div class="card">
        <h3>Walk-Forward Out-of-Sample DA MAE by Season ($/MWh)</h3>
        {_fig_html(fig_seas)}
      </div>
    </div>

    <div class="card">
      <h3>Rejected Ideas Summary (Failed Promotion Gate in 540d OOS)</h3>
      <div class="scroll-x">
        <table>
          <thead><tr><th>Tested Idea</th><th>Measured Impact</th><th>Why Excluded</th></tr></thead>
          <tbody>
            <tr><td><code>LOUISIANA.HUB</code> (w/ South load/solar/outages)</td><td class="mono">+$706 &middot; Sharpe 0.03 &middot; DD -$20,226</td><td>Decoupled Gulf Coast weather &amp; fuel regime creates structural drag.</td></tr>
            <tr><td><code>MICHIGAN.HUB</code> (w/ Detroit wx &amp; LRZ2_7)</td><td class="mono">+$13,599 &middot; Sharpe 0.80 &middot; DD -$10,781</td><td>Diluted North Central portfolio P&amp;L and Sharpe.</td></tr>
            <tr><td>4 compact gas-stress proxies (<code>hh_z_30d</code>, <code>gas_x_hdd</code>, etc.)</td><td class="mono">Ensemble Sharpe 2.03 &rarr; 1.23</td><td>Only 1&ndash;2 polar vortex events in 2 years; overfits cold snaps and doubles MaxDD.</td></tr>
            <tr><td><code>ILLINOIS.HUB</code> spread inside <code>MINN.HUB</code></td><td class="mono">Model A Sharpe 1.83 &rarr; 0.81</td><td>Hurt performance even excluding Sep 17 spike.</td></tr>
            <tr><td>Symmetric <code>LogReg</code> spike veto</td><td class="mono">+$35.7K &rarr; +$19.4K</td><td>Blocked profitable post-spike <code>INC</code> rebounds.</td></tr>
            <tr><td><code>B_wind_netload</code> / <code>C_gas_heatrate</code> / Ridge blend</td><td class="mono">Sharpe 0.69&ndash;0.88</td><td>Noisier than frozen <code>A</code> &amp; <code>D</code>; hurt live ensemble stability.</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <footer>Research Lab · Offline stress tests &amp; backtests · Paper trading only · Public MISO, Open-Meteo, NNG &amp; FRED data</footer>
  </div>
</body>
</html>
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "research.html"
    out.write_text(html)
    logger.info("Built Research Lab page -> %s", out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_research_page()
