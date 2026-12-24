# MISO `MINN.HUB` — DA Virtual Trading Desk

Automated, leak-free Day-Ahead (DA) LMP forecasting and virtual `INC`/`DEC` paper-trading pipeline targeting **`MINN.HUB`** (MISO North / LRZ1), with a live **`3-Hub Equal`** (`MINN + IL + IN`) diversified benchmark.

* **Live Dashboard:** https://adamclausen.github.io/miso-da-forecast/
* **Model Strategy & Probability Guide:** https://adamclausen.github.io/miso-da-forecast/models.html *(plain-English intuition, exact math, interactive trade simulator & linked glossary)*

---

## Market Framing
* **Settlement Location:** `MINN.HUB` (`LMP = MEC + MCC + MLC`, fixed EST operating hours HE 1–24), plus `ILLINOIS.HUB` and `INDIANA.HUB` for the 3-hub benchmark.
* **Gate Closure / Anti-Leakage Cutoff:** Strictly aligned to MISO DA bid close at **10:30 AM ET / 9:30 AM CT on D−1**. Zero D−0 actuals, zero D−1 RT settlements (RT/DART lags shifted ≥ 48h). Negative LMPs preserved verbatim.
* **Transaction & Uplift Drag (Dynamic Vol-Fee):** Upgraded from a flat `$0.50/MWh` fee to a conservative volatility-linked RSG/uplift proxy:
  `fee(σ_D−2) = clip($0.50 + $0.04 × max(0, σ_D−2 − $15), $0.50, $5.00)/MWh`.

## Architecture
* **Market & Fundamental Feeds (100% Free & Public):**
  * Single deduplicated MISO Ex-Post DA/RT hourly LMP CSV pull (`MINN.HUB`, `ILLINOIS.HUB`, `INDIANA.HUB`) + MTLF load forecasts (`LRZ1`, `LRZ4`, `LRZ6`, `MISO`)
  * MISO `MOM` regional wind, solar & generation outage forecasts (`North`, `Central`, `MISO` — Planned / Forced / Unplanned / Derated MW)
  * Open-Meteo hub-height (80m/100m) wind corridor feeds (Fargo ND, Sioux Falls SD, Worthington MN, Mason City IA) + local city weather (`KMSP`, Chicago, Indianapolis)
  * FRED `DHHNGSP` Henry Hub daily spot (situational dashboard context only—excluded from ML)
  * NWS Twin Cities active alerts + **FERC-mandated Northern Natural Gas (NNG) Critical Notices / OFOs** (public JSON API) + targeted MN/MISO/Gas RSS headlines
* **Live 4-Racer Comparison (1.0 MW scale, Dynamic Vol-Fee `$0.50–$5.00/MWh`):**
  * **`Model A (Base)`:** 86 baseline features, frozen `1.0 MW` flat (`+$26,237`, `1.83` Sharpe flat / `1.5+` DynFee).
  * **`Model D (Solar+Outages)`:** 97 features adding MISO solar & outage forecasts, frozen `1.0 MW` flat (`+$30,816`).
  * **`Ensemble (AD · Vol-Sized)` *(primary working model)*:** Equal-weight `50% A + 50% D` (zero tuned weights) × `clip(D−2 std / $20, 0.50, 1.50) MW` + **`−$5,000` live drawdown brake** (`0.5×` size when settled equity drops > `$5K` below peak).
  * **`3-Hub Equal (MINN + IL + IN)`:** `0.33 MW × 3 = 1.0 MW`, same `Ensemble (AD · Vol-Sized)` logic per hub with local city weather & true regional load/solar/outages.
* **Execution Rule (`INC`/`DEC`):**
  * **`INC` (`+q MW`):** `spread_p50 > +$2.00/MWh` and `P(|DART| > $100) < 15%`
  * **`DEC` (`−q MW`):** `spread_p50 < −$5.00/MWh` and `P(|DART| > $100) < 15%`
  * Otherwise `SKIP`.
* **Risk Overlay:** Automated daily `GREEN` / `AMBER` / `RED` tail-risk brief synthesizing NWS alerts, **active NNG pipeline Force Majeure/OFO notices**, and grid/gas headlines (`gemini-3.5-flash` with deterministic fallback).

## Out-of-Sample Summary (540 Days · `$100K` Paper Desk · Dynamic Vol-Fee `$0.50–$5.00/MWh`)
* **DA Curve (`comp_resid`):** `$10.32` MAE (vs. `$14.76` D−1 persistence), `81.8%` P10–P90 coverage, `67.6%` spike recall (`>$100/MWh`).
* **Virtual Strategy (apples-to-apples `1.0 MW` scale, Dynamic Vol-Fee):**
  * **`Ensemble (AD · Vol-Sized)` (`MINN.HUB`):** **`+$44,488`** (`+$52,524` @ flat `$0.50`), **`1.94` Sharpe**, **`−$8,217` MDD** *(Jan 2026 polar vortex drove 63% of P&L; `ex-Jan-2026` = `+$12,472` DynFee)*
  * **`3-Hub Equal (MINN + IL + IN)`:** **`+$33,716`**, **`1.65` Sharpe**, **`−$7,690` MDD** *(drops worst DD slightly vs. `MINN.HUB` alone at lower return)*
  * **`Model D (Solar+Outages)`:** `+$30,816` (`+$36,191` @ flat `$0.50`)
  * **`Model A (Base)`:** `+$26,237` (`+$31,720` @ flat `$0.50`)
  * *Benchmark (`Always INC`, 1 MW flat):* `+$15,310` (`+$22,338` @ flat `$0.50`)

## One-Off Monte Carlo Stress Check (`10,000` Trials · 7-Day Block Bootstrap · `MINN.HUB` Ensemble AD)
* **12-Month Projection:** Median **`$125,338`** (Mean `$130,257`), `6.9%` losing-year odds, worst-5% MaxDD **`−$14,806`**, `24.0%` chance of `DD < −$10K`.
* **18-Month Projection:** Median **`$140,554`** (Mean **`$144,830`**, matching the actual `$144,488` backtest), `3.5%` losing-year odds, worst-5% MaxDD **`−$16,625`**.
* **Why we added the `−$5,000` Drawdown Brake (`0.5×` size):** Cut odds of `DD < −$10K` from **`24.0% → 10.0%`** and trimmed worst-5% 18-mo MaxDD by **28% (`−$16,625 → −$11,948`)** while keeping ~95% of upside (`+$140.4K` mean vs. `+$144.8K`).

## Key Iterations & Experiments Tested
### Promoted Live
1. **Replaced `Ensemble (ABCD)` with `Ensemble (AD)` (50/50):** Dropping noisy `B_wind_netload` & `C_gas_heatrate` boosted flat-fee P&L `+$27.1K → +$35.7K`, Sharpe `1.52 → 2.03`, and cut MaxDD 35% (`−$10,878 → −$7,029`).
2. **Added `D−2` Volatility-Tiered Sizing (`0.5–1.5 MW`):** Broad plateau across cutoffs and both 2025/2026 (`ex-Jan` included); harvests fatter post-volatility DA insurance premiums using *less* average MW (`0.66` vs. `0.70` flat).
3. **Upgraded to Dynamic Vol-Fee (`$0.50–$5.00/MWh`):** Triples fee drag vs. flat `$0.50` for realistic RSG/uplift stress testing.
4. **Added `−$5,000` Drawdown Brake (`0.5×` size):** Validated via one-off 10,000-trial Block-Bootstrap Monte Carlo.
5. **Added Live NNG Critical Pipeline Notices / OFOs:** Directly ingested from NNG's public JSON API into `ingest_news.py` + Gemini Risk Brief.
6. **Added Dedicated Strategy & Math Guide (`docs/models.html`):** Plain-English explanations, collapsible math deep-dives, interactive simulator, and linked glossary.
7. **Built & Cleaned Up `3-Hub Equal (MINN + IL + IN)`:** Consolidated MISO ingest to one deduplicated call, fixed a silent `D+1` live-feature `NaN` bug in `hub_portfolio_live.py`, and reused live `Ensemble (AD)` directly for `MINN.HUB`.

### Tested & Excluded (Failed OOS Benchmarks)
* **`LOUISIANA.HUB` (`MISO South`):** `+$706` (`0.03` Sharpe, `−$20,226` MDD) even with true `LRZ8_9_10` / `South` data — structural mismatch, dropped.
* **`MICHIGAN.HUB` (`LRZ2_7` + Detroit wx):** `+$13,599` (`0.80` Sharpe) — dragged `3-Hub` down, dropped.
* **Lagged Henry Hub Gas Proxies (`corridor_hdd`, `hh_z_30d`, `gas_x_hdd`, `gas_chg5_x_hdd`):** Cut `Ensemble (AD)` P&L `+$35.7K → +$24.2K`, Sharpe `2.03 → 1.23`, doubled MaxDD.
* **`ILLINOIS.HUB` Spread Inside `MINN.HUB` (`G_plus_il_spread`):** Cut `Model A` Sharpe `1.83 → 0.81` and hurt `Model D` even when Sep 17 was caught.
* **Linear `LogisticRegression` Spike Veto:** High AUC (`0.895`) but slashed P&L `+$35.7K → +$19.4K` by blocking winning post-spike `INC` rebounds.
* **Dynamic Momentum / Risk-Parity Hub Weights:** Underperformed simple `Equal (0.33 MW × 3)` (chased mean-reverting winners).
* **Cross-Hub `D−2` Stress Inside `Model D`:** Slashed solo `Model D` Sharpe `1.73 → 1.27`.
* **Forced Extreme-Weather `DEC` Overrides:** Added extra `DEC` trades without improving P&L or Sharpe.

## Automation
GitHub Actions executes end-to-end with static GitHub Pages deployment (`docs/index.html` + `docs/models.html`):
* **Daily (`12:17 UTC` / `6:17 AM CST` off-peak):** Single deduplicated 3-hub MISO pull → refresh Open-Meteo weather (MN corridor + Chicago/Indy), MISO `MOM` wind/solar/outages, FRED gas & NNG Critical Notices → rebuild cutoff-aligned features → settle prior DA/RT → log D+1 bids for `Model A`, `Model D`, `Ensemble (AD · Vol-Sized)` (with `−$5K` DD brake), and `3-Hub Equal` → update Risk Brief & redeploy both pages.
* **Weekly (Sundays `14:00 UTC`):** Champion-vs-challenger retrain gate and spread/ensemble model refresh.

---
*Paper trading and research only. All inputs are public market, pipeline, weather, and fuel data.*
