# MISO `MINN.HUB` Day-Ahead Power Price Forecasting & Paper Trading

## Goal
Build a leak-free **Day-Ahead (DA) hourly power price forecasting pipeline** for the **Minneapolis / St. Paul area (MISO `MINN.HUB`)**, paired with a **live paper-trading & virtual battery simulator** to evaluate real-world forecast value over time.

---

## Key Decisions & Domain Context
* **Target Variable:** **`MINN.HUB` Day-Ahead hourly LMP** (`$/MWh`).
  * Store and optionally model the 3 LMP components separately:
    `LMP = MEC (Marginal Energy) + MCC (Marginal Congestion) + MLC (Marginal Losses)`.
  * **Negative prices are real and frequent** in MISO North (wind PTCs + trapped transmission congestion + inflexible baseload). **Never clip prices at `$0` or apply `log(price)`.**
* **Decision Cutoff (Anti-Leakage Rule):**
  * MISO Day-Ahead bids close at **10:30 AM ET / 9:30 AM CT on Day D-1** for all 24 operating hours of Day D.
  * Every feature used to predict Day D must be strictly available **before 9:30 AM CT on Day D-1**:
    * ✅ Weather *forecasts* for Day D from runs available by D-1 morning
    * ✅ MISO load *forecast* for Day D published before cutoff
    * ✅ Prior cleared DA LMPs (D-1 and earlier) and finalized RT LMPs / forecast errors (D-2 and earlier)
    * ❌ Never Day D actual weather, actual load, or actual wind output
* **Grid Context:** MISO North prices are heavily shaped by **both** Twin Cities load *and* **western wind corridor congestion** (ND, SD, western MN, northern IA).

---

## Data Sources (Free & Public to Start)
1. **MISO Market Data:**
   * Start fast with the open-source Python library **`gridstatus`** (`miso.get_lmp(..., market="DAY_AHEAD_HOURLY")`, `miso.get_load_forecast(...)`).
   * Optional upgrade: **MISO Data Exchange API** (`data-exchange.misoenergy.org` — free account + instant API keys for **Pricing API** and **LGI API**).
   * Initial history window: **2–3 years** (keeps training aligned with the current grid regime; Minnesota is adding 700+ MW to 1+ GW of battery storage through 2027, so monitor for regime shift/drift).
2. **Weather Data (Open-Meteo, no API key required):**
   * Use **Historical Forecast API** for leak-free backtesting and **Forecast API** for daily live runs.
   * **Load signal (Twin Cities):** `KMSP` — temperature, dew point/humidity, cloud cover/solar irradiance, derived HDD/CDD.
   * **Wind supply & congestion signal (Regional Wind Corridor):** **80m–100m hub-height wind speed & gusts** across key Upper Midwest wind zones (e.g., Fargo ND, Sioux Falls SD, Worthington/Marshall MN, Mason City IA).
3. **Phase 2 Add-On:** Natural gas daily prices (Henry Hub + regional Upper Midwest basis such as Ventura / NNG Demarc / Chicago Citygate if freely accessible).

---

## Project Structure
```text
miso-da-forecast/
├── data/
│   ├── raw/          # Cached raw MISO + Open-Meteo pulls
│   └── processed/    # Cleaned, cutoff-aligned Parquet datasets
├── src/              # Ingestion, features, modeling, paper-trading scripts
├── models/           # Saved quantile models
├── reports/          # Daily forecasts, virtual battery & paper-trade P&L
└── PLAN.md           # This file
```

* **Recommended Stack:** Python + **Parquet / DuckDB** (local, zero server overhead) + **LightGBM** (`quantile` objective).

---

## Phased Build Plan

### Phase 1: Setup & Data Ingestion
* Create virtual environment + `requirements.txt` (`gridstatus`, `pandas`, `pyarrow`, `duckdb`, `requests`, `lightgbm`, `scikit-learn`, `matplotlib`).
* `src/ingest_miso.py`: Pull `MINN.HUB` DA hourly LMPs (with `MEC`, `MCC`, `MLC` if available), RT hourly/5-min LMPs (for paper-trading settlement), and load forecasts into `data/raw/`.
* `src/ingest_weather.py`: Pull Open-Meteo historical forecast + live forecast data for Twin Cities + 3–4 wind-corridor coordinates into `data/raw/`.

### Phase 2: Feature Pipeline & Baselines
* `src/features.py`: Align all inputs strictly to the **D-1 9:30 AM CT** cutoff. Add:
  * Calendar features (hour, day of week, month, holidays, DST)
  * Lag & rolling features (D-1 same hour, D-7 same hour, trailing volatility)
  * Derived HDD/CDD and wind-speed power proxy
* Save processed modeling table to `data/processed/`.
* Build naive baselines first: **same hour yesterday (D-1)** and **same hour last week (D-7)**.

### Phase 3: Model v1 (Probabilistic Forecasting)
* Train **LightGBM** quantile models (**P10 / P50 / P90**) using **walk-forward time-series validation** (never random k-fold).
* Compare predicting **total LMP directly** vs. **`MEC` + `MCC` + `MLC` separately**.
* Evaluate **MAE, pinball loss, negative-price recall, and spike recall** broken down by season and peak/off-peak hours.

### Phase 4: Daily Runner & Paper Trading Tracker
* `src/predict_daily.py`: Generate tomorrow's 24-hour `MINN.HUB` curve (`P10 / P50 / P90`) and log it to `reports/` *before* the D-1 9:30 AM CT cutoff (creating a true out-of-sample track record).
* `src/paper_trade.py`: Track two hypothetical benchmarks against realized MISO prices:
  1. **Virtual DA vs. RT spread** (directional signal with simple risk caps to account for tail spikes).
  2. **Virtual Battery Simulator** (`100 MW / 400 MWh`, 4-hour duration, 85% round-trip efficiency, 1 cycle/day) comparing **model-dispatched P&L** vs. **perfect-hindsight upper bound** vs. **simple heuristic** (charge cheapest fixed hours, discharge peak fixed hours).

---

## Notes & Guardrails
* Paper trading only—real MISO wholesale participation requires institutional capitalization/credit and compliance.
* Keep all timestamps explicitly timezone-aware (`America/Chicago` or `UTC`) to avoid DST bugs.
* Track model drift as large Minnesota BESS projects (Blue Lake, Snowshoe, Sherco, Benton) come online through 2027.
