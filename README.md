# MISO `MINN.HUB` — DA Virtual Trading Desk

Automated, leak-free Day-Ahead (DA) LMP forecasting and virtual `INC`/`DEC` paper-trading pipeline targeting **`MINN.HUB`** (MISO North / LRZ1).

**Live Dashboard:** https://adamclausen.github.io/miso-da-forecast/

---

## Market Framing
* **Settlement Location:** `MINN.HUB` (`LMP = MEC + MCC + MLC`, fixed EST operating hours HE 1–24).
* **Gate Closure / Anti-Leakage Cutoff:** Strictly aligned to MISO DA bid close at **10:30 AM ET / 9:30 AM CT on D-1**. Zero D-0 actuals, zero D-1 RT settlements (RT/DART lags shifted ≥ 48h). Negative LMPs preserved verbatim.
* **Products Simulated:** Pure financial virtuals (`1 MW` flat) against realized RT Ex-Post hourly LMPs, net of an assumed **`$0.50/MWh`** transaction/RSG drag.

## Architecture
* **Market & Fundamental Feeds:**
  * MISO Ex-Post DA/RT hourly LMPs (node-filtered CSV ingest) & MTLF load forecasts (`LRZ1`, `MISO`)
  * MISO MOM regional wind, solar & generation outage forecasts (`North`, `Central`, `MISO` — Planned / Forced / Unplanned / Derated MW)
  * Open-Meteo hub-height (80m/100m) wind corridor feeds (Fargo ND, Sioux Falls SD, Worthington MN, Mason City IA) + `KMSP` load-weather covariates
  * FRED `DHHNGSP` Henry Hub daily spot (lagged ≤ D-2)
  * NWS Twin Cities active alerts + targeted grid/weather/gas RSS feeds
* **Models (Expanding Walk-Forward CV, 18 × 30d OOS folds):**
  * **DA Curve:** Residual quantile GBDTs predicting `ΔMEC`, `ΔMCC`, `ΔMLC` vs. D-1 same hour (`P10 / P50 / P90`).
  * **Live 3-Model Race (shadow-tracked concurrently on unseen days):**
    * **`Model A (Base)`:** 86 baseline features (`+$31,688`, `1.83` Sharpe, `−$7,018` MDD).
    * **`Model D (Solar+Outages)`:** 97 features adding MISO `North`/`MISO` solar & outage forecasts (`+$36,191`, `2.02` Sharpe, `−$7,131` MDD).
    * **`Ensemble (ABCD)`:** Equal-weight blend of `A + B_wind_netload + C_gas_heatrate + D_solar_outages` (`$18.45` MAE, `0.835` AUC, `67.7%` win rate).
* **Execution Rule (`INC`/`DEC`):**
  * **`INC` (`+1 MW`):** `E[DART] > $2.00/MWh` and `P(tail) < 15%`
  * **`DEC` (`−1 MW`):** `E[DART] < −$5.00/MWh` and `P(tail) < 15%`
  * Otherwise `SKIP`.
* **Risk Overlay:** Automated daily `GREEN` / `AMBER` / `RED` tail-risk brief synthesizing NWS alerts, grid/outage headlines, and gas-market drivers (via `gemini-3.5-flash` with deterministic fallback).

## Out-of-Sample Summary (540 Days · `$100K` Paper Desk · `$0.50/MWh` Fee)
* **DA Curve (`comp_resid`):** `$10.32` MAE (vs. `$14.76` D-1 persistence), `81.8%` P10–P90 coverage, `67.6%` spike recall (`>$100/MWh`).
* **Tail Classifier (`|DART| > $100`):** `0.829` ROC-AUC (`0.841` with `B_wind_netload`).
* **Virtual Strategy (`INC > $2` + `DEC < −$5`, `1 MW` flat, `$0.50/MWh` fee):**
  * `Model A (Base)`: `+$31,688` (`+31.7%`), `1.83` Sharpe, `−$7,018` MDD
  * `Model D (Solar+Outages)`: `+$36,191` (`+36.2%`), `2.02` Sharpe, `−$7,131` MDD
  * `Ensemble (ABCD)`: `+$26,038` (`+26.0%`), `1.47` Sharpe, `−$10,882` MDD *(best calibration: `$18.45` MAE / `0.835` AUC)*
  * *Benchmark (`Always INC`, 1 MW flat):* `+$22,338` (`+22.3%`), `0.90` Sharpe, `−$16,975` MDD

## Automation
GitHub Actions executes end-to-end with static GitHub Pages deployment (`docs/index.html`, tabbed `Active / Yesterday / All History` ledger + clickable KPI detail modals):
* **Daily (`13:00 UTC`):** Refresh feeds → rebuild cutoff-aligned features → settle prior DA/RT → log D+1 bids for `Model A`, `Model D` & `Ensemble (ABCD)` → update paper ledger & risk brief → redeploy dashboard.
* **Weekly (Sundays `14:00 UTC`):** Champion-vs-challenger retrain gate and spread/ensemble model refresh.

---
*Paper trading and research only. All inputs are public market/weather/fuel data.*
