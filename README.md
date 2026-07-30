# Grid Demand Forecasting & Carbon-Aware Dispatch

Hourly electricity demand forecasting and least-cost generation dispatch for two
U.S. grid regions — **CISO** (California ISO) and **ERCO** (ERCOT, Texas).

M.S. Data Science capstone project. The system forecasts demand at multiple
horizons with calibrated uncertainty ranges, then turns each forecast into an
hourly generation plan that balances cost against carbon emissions.

> **Status: work in progress.** The forecasting models, dispatch optimizer, and
> Flask application are working and validated locally. Public deployment is not
> yet complete.

---

## What it does

1. **Forecasts demand** at 1-hour, 1-day, and 1-week horizons, for both regions
2. **Quantifies uncertainty** — every forecast comes with a calibrated 90%
   confidence range, not just a point estimate
3. **Optimizes dispatch** — a linear program finds the cheapest mix of generation
   sources that meets the forecast, subject to capacity limits and renewable
   availability
4. **Models carbon policy** — an adjustable carbon price shows how emissions and
   costs shift as pollution becomes more expensive
5. **Monitors itself** — a drift monitor flags when model accuracy has degraded
   enough to warrant retraining

---

## Results

Final test-set performance (XGBoost, early-stopped, held-out data):

| Region | Horizon | MAE (MWh) | MAPE | vs. Persistence |
|--------|---------|-----------|------|-----------------|
| CISO   | 1 hour  | 562       | 2.18% | **+33%** |
| CISO   | 1 day   | 884       | 3.40% | **+30%** |
| CISO   | 1 week  | 1,183     | 4.47% | **+27%** |
| ERCO   | 1 hour  | 575       | 1.01% | **+59%** |
| ERCO   | 1 day   | 2,287     | 4.05% | **+13%** |
| ERCO   | 1 week  | 3,421     | 5.98% | **+29%** |

"vs. Persistence" is the reduction in error against a persistence baseline
(assume demand stays at its current value) — the standard reference for
short-horizon forecasting. The models also beat a seasonal-naive baseline and
EIA's own published day-ahead forecast.

XGBoost outperformed an LSTM at every region and horizon on this data.

---

## Data sources

| Source | Provides |
|--------|----------|
| **EIA-930** | Hourly demand, generation by fuel type, EIA's own day-ahead forecast |
| **Open-Meteo** | Weather — temperature, wind, solar radiation, humidity, cloud cover |
| **NOAA Climate Normals** | 1991–2020 hourly baselines, used to compute weather anomalies |
| **Calendar** | Hour, day-of-week, month, weekend and US/state holiday flags |

Roughly 80,000 hourly records per region, spanning 2022 to present.

---

## Approach

**Feature engineering** — demand lags (1h, 24h, 48h, 168h), rolling statistics
(24h and 168h windows), cyclical time encodings, cooling/heating degree hours,
weather anomalies against climate normals, and interaction terms.

**Leakage control** — an explicit assertion verifies that no feature for horizon
*h* contains information unavailable at forecast time. Demand history is taken at
the forecast origin; weather and calendar features are the forecast for the
target hour.

**Validation** — chronological train/validation/test split (no shuffling),
expanding-window cross-validation, and a train-vs-validation-vs-test comparison
to separate overfitting from genuine distribution drift.

**Uncertainty** — separate quantile models (P05/P50/P95) with a calibration
margin fitted on validation data, so the stated 90% coverage is verified rather
than assumed.

**Dispatch optimization** — a PuLP linear program minimizes cost (optionally
weighted by a carbon price) subject to meeting forecast demand, generator
capacity ceilings, and hourly renewable availability.

---

## Repository structure

```
├── notebooks/
│   └── Pavan_Notebook.ipynb    Full pipeline: ingestion → features → models → optimizer
├── model/
│   └── grid_forecast_models.joblib   Trained models + serving snapshot
├── templates/
│   └── index.html              Dashboard UI
├── app.py                      Flask application and API routes
├── optimizer.py                PuLP economic dispatch
├── live_features.py            Live data fetch + feature engineering for real-time forecasts
├── requirements.txt            Pinned dependencies
├── .env.example                Required environment variables (no secrets)
└── Procfile                    Production server config
```

---

## Running locally

```bash
git clone https://github.com/YOUR-USERNAME/grid-demand-optimizer.git
cd grid-demand-optimizer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

The dashboard runs from the bundled model snapshot with no configuration. For
**live forecasting** (fetching current weather and demand at request time), set
a free [EIA API key](https://www.eia.gov/opendata/):

```bash
export EIA_API_KEY=your_key_here   # Windows PowerShell: $env:EIA_API_KEY="your_key_here"
```

### API endpoints

| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Dashboard |
| `/health` | GET | Bundle load status |
| `/predict` | POST | Forecast + dispatch from the stored snapshot |
| `/api/forecast` | POST | JSON forecast |
| `/api/forecast-live` | POST | Live forecast from freshly fetched data |
| `/api/dispatch` | POST | Dispatch solution for arbitrary demand |
| `/api/model-health` | GET | Drift monitor status |

---

## Limitations

Stated plainly, because they affect how results should be read:

- **Generator cost and carbon figures are illustrative** (EPA eGRID–style
  averages), not measured values for specific plants in either region.
- **Renewable availability is recorded output, not a forecast.** The project
  forecasts demand, not wind/solar generation, so dispatch uses actual recorded
  renewable output for the reference hour.
- **Snapshot mode reflects one fixed moment.** Its age grows with the forecast
  horizon by construction — a valid *N*-hour-ahead training example requires real
  data *N* hours past its origin. Use live mode for current numbers.
- **EIA publishes demand with a lag**, so live forecasts are anchored to the most
  recent hour with complete data rather than the current clock time.
- This is a **decision-support prototype**, not a production grid planning tool.

---

## Next steps

- Public deployment
- Renewable generation forecasting, to replace recorded availability in dispatch
- Region-specific cost and capacity data in place of illustrative figures
- Backtesting live forecasts against realized demand
