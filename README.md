# Grid Demand Forecasting & Carbon-Aware Dispatch

Hourly electricity demand forecasting and least-cost generation dispatch for two
U.S. grid regions — **CISO** (California ISO) and **ERCO** (ERCOT, Texas).

M.S. Data Science capstone project. The system forecasts demand at multiple
horizons with calibrated uncertainty ranges, then turns each forecast into an
hourly generation plan that balances cost against carbon emissions.

**Live:** https://grid-demand-optimizer-261123635756.us-central1.run.app

---

## What it does

1. **Forecasts demand** at 1-hour, 1-day, and 1-week horizons, for both regions
   — from a stored snapshot, or genuinely live by fetching current weather and
   demand at request time
2. **Quantifies uncertainty** — every forecast comes with a calibrated 90%
   confidence range, not just a point estimate
3. **Optimizes dispatch** — a linear program finds the cheapest mix of generation
   sources that meets the forecast, subject to capacity limits and renewable
   availability, at an adjustable carbon price
4. **Benchmarks itself against EIA's own forecast** — live, on the same chart,
   not just in an offline notebook
5. **Monitors itself** — a drift monitor flags when model accuracy has degraded
   enough to warrant retraining
6. **Retrains without redeploying** — a new model bundle uploaded to Cloud
   Storage goes live within minutes, no rebuild required

---

## Results

Final test-set performance (XGBoost, early-stopped, held-out data):

| Region | Horizon | MAE (MWh) | MAPE | vs. Persistence |
|--------|---------|-----------|------|-----------------|
| CISO   | 1 hour  | 547       | 2.15% | **+33%** |
| CISO   | 1 day   | 824       | 3.21% | **+34%** |
| CISO   | 1 week  | 1,201     | 4.61% | **+25%** |
| ERCO   | 1 hour  | 519       | 0.94% | **+62%** |
| ERCO   | 1 day   | 2,047     | 3.66% | **+21%** |
| ERCO   | 1 week  | 3,289     | 5.87% | **+31%** |

"vs. Persistence" is the reduction in error against a persistence baseline
(assume demand stays at its current value) — the standard reference for
short-horizon forecasting.

XGBoost beat an LSTM in 29 of 30 stability runs across five random seeds.
Prediction intervals are calibrated, not assumed — measured coverage on
held-out data runs 86.9–90.9% against a 90% target.

### vs. EIA's own day-ahead forecast

The obvious next question after "how accurate is it" is "accurate compared to
what." EIA publishes its own day-ahead demand forecast, so it's a real,
non-trivial baseline — not a strawman. Measured across the full test set
(~6,000 hours per region):

| Region | This model (MAE) | EIA's forecast (MAE) |
|--------|------------------:|----------------------:|
| CISO   | **861**           | 2,445                 |
| ERCO   | 2,200             | **1,145**             |

The model wins clearly in CISO. EIA's own forecast wins clearly in ERCO. Both
numbers are reported here because that's what the data actually shows — a
region-specific split, not a uniform win, and worth taking at face value
rather than explaining away. Best guess as to why: ERCOT runs one of the
largest deregulated wholesale markets in the country, with a lot more
institutional forecasting investment behind it than a semester project can
match. That's a hypothesis, not something verified here.

---

## The optimizer

A forecast says how much power is needed. It doesn't say what to actually run.
`optimizer.py` solves a PuLP linear program that picks the cheapest generation
mix meeting forecasted demand, given each source's cost, capacity, and (for
wind/solar) actual recorded availability for that hour.

Two things worth knowing about the results, since they're not obvious going
in:

- **CISO can meet a typical hour almost entirely from nuclear, hydro, wind, and
  solar** — 94–96% clean in practice, essentially zero coal. Not scripted;
  it's what the solver picks as cheapest given real capacity numbers.
- **ERCO structurally can't.** Even maxing every clean source available, a real
  gap remains that only gas or coal can fill. That's a capacity fact about the
  grid, not something a carbon price can fix.
- **Carbon pricing has a real tipping point.** In one measured sweep, a
  $10/tCO2 price cut ERCO's emissions ~30% as coal got priced out in favor of
  gas. Past that, pushing to $200/tCO2 added ~170% more cost with zero further
  emissions reduction — there was nothing cleaner left to switch to. The
  optimizer surfaces exactly where a carbon tax stops working and a capacity
  investment becomes the only remaining lever.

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
weather anomalies against climate normals, and interaction terms. Ablation
testing confirms these aren't decorative — removing `demand_cur` alone
degrades ERCO's 1-hour forecast by 262%.

**Leakage control** — an explicit assertion verifies that no feature for
horizon *h* contains information unavailable at forecast time. Demand history
is taken at the forecast origin; weather and calendar features are the
forecast for the target hour, not hindsight.

**Live serving** — `live_features.py` fetches real weather and demand at
request time and builds a model-ready row using the same feature logic as
training, so live and offline predictions can't silently diverge. Getting this
right took two real fixes: the training pipeline's row-builder assumes the
true future demand is always available (fine for training, broken for a live
request asking about an hour that hasn't happened), and both the weather and
EIA-forecast fetchers originally only looked forward from "now" — which
quietly breaks short-horizon forecasts once real-world publication lag is
accounted for. Both are fixed; see `build_live_row()` and the `past_days` /
`hours_back` parameters if the mechanics are of interest.

**Validation** — chronological train/validation/test split (no shuffling),
expanding-window cross-validation, and a train-vs-validation-vs-test
comparison to separate overfitting from genuine distribution drift.

**Uncertainty** — separate quantile models (P05/P50/P95) with a calibration
margin fitted on validation data, so the stated 90% coverage is verified
rather than assumed.

**Drift monitoring** — compares recent error against a normal baseline,
per region and horizon. One real gotcha worth documenting: the first version
compared the current week against a baseline blended from many months, which
made every summer look like model failure regardless of whether the model was
actually stale. Fixed by matching the baseline to the same calendar month
being evaluated — cleared the false alarms while keeping the real ones.

---

## Deployment

Runs as a self-contained Flask app on Google Cloud Run — Docker image built
from the repo, `gunicorn` with multiple worker processes and threads so
concurrent requests don't queue behind each other (load-tested at 100
simultaneous requests, zero failures).

A few specific decisions worth noting:

- **The EIA API key lives in Secret Manager**, not in the code — the repo is
  public, so anything hardcoded would be exposed. The app is granted
  read-only access to the one secret it needs at deploy time.
- **The model bundle lives in Cloud Storage, not baked into the image.** The
  app downloads it at startup and a background thread checks for a newer
  version every 5 minutes. Retraining in the notebook and uploading a new
  bundle is enough to update the live model — no rebuild, no redeploy, no
  downtime.
- **Pushing to `main` deploys automatically** via Cloud Run's built-in
  continuous deployment, connected directly to this repo.

None of this was frictionless to get right — wrong build directories silently
falling back to a generic auto-builder instead of the actual Dockerfile,
missing IAM grants on both Secret Manager and the storage bucket, and
Python's own stdout buffering hiding every diagnostic log inside the
container being debugged, were all real problems along the way, not
hypothetical ones.

---

## Repository structure

```
├── notebooks/
│   └── Pavan_Notebook.ipynb    Full pipeline: ingestion → features → models → optimizer
├── model/
│   └── grid_forecast_models.joblib   Trained models + serving snapshot (fallback if GCS unset)
├── templates/
│   └── index.html              Dashboard UI
├── app.py                      Flask application, routes, and GCS-backed hot-reload
├── optimizer.py                PuLP economic dispatch
├── live_features.py            Live data fetch + feature engineering for real-time forecasts
├── requirements.txt            Pinned dependencies (match the bundle's saved versions exactly)
├── Dockerfile                  Container build for Cloud Run
├── .env.example                Required environment variables (no secrets)
└── Procfile                    gunicorn config for local/Heroku-style deploys
```

---

## Running locally

```bash
git clone https://github.com/PM1304PM/grid-app-pavan.git
cd grid-app-pavan

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

### Notebook (local)

The training notebook runs on this machine and writes artifacts under `data/` and `model/`. Use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -r requirements-notebook.txt

copy .env.example .env             # Windows
# cp .env.example .env             # macOS / Linux
# then put your EIA key in .env as EIA_API_KEY=...

jupyter notebook Notebook_for_Pavan_capstone.ipynb
```

Leave `EIA_API_KEY = ""` in the notebook. If `.env` or the environment has a key, the configuration cell loads it. Without a key, ingestion uses the synthetic-demand fallback so the rest of the notebook can still run.

The dashboard runs from the bundled model snapshot with no configuration. For
**live forecasting** (fetching current weather and demand at request time), put
a free [EIA API key](https://www.eia.gov/opendata/) in `.env` as
`EIA_API_KEY=...`. The app loads `.env` at startup. You can also export it:

```bash
export EIA_API_KEY=your_key_here   # Windows PowerShell: $env:EIA_API_KEY="your_key_here"
```

To point at a Cloud Storage bucket instead of the local model file (matching
how production actually runs):

```bash
export GCS_BUCKET=your-bucket-name
export GCS_BLOB_NAME=grid_forecast_models.joblib
```

### API endpoints

| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Dashboard |
| `/health` | GET | Bundle load status |
| `/predict` | POST | Forecast + dispatch from the stored snapshot |
| `/api/forecast` | POST | JSON forecast |
| `/api/forecast-live` | POST | Live forecast, dispatch, and EIA comparison from freshly fetched data |
| `/api/dispatch` | POST | Dispatch solution for arbitrary demand |
| `/api/model-health` | GET | Drift monitor status |

---

## Limitations

Stated plainly, because they affect how results should be read:

- **Generator cost and carbon figures are illustrative** (EPA eGRID–style
  averages), not measured values for specific plants in either region.
- **Renewable availability is recorded output, not a forecast** — even in live
  mode. The project forecasts demand, not wind/solar generation, so dispatch
  uses actual recorded renewable output for the reference hour.
- **Snapshot mode reflects one fixed moment.** Its age grows with the forecast
  horizon by construction — a valid *N*-hour-ahead example requires real data
  *N* hours past its origin. Live mode exists specifically to sidestep this.
- **EIA publishes demand and forecasts with a lag**, and that lag varies a lot
  by region — measured directly, ERCO's own forecast can trail real time by
  over 24 hours versus under an hour for CISO.
- This is a **decision-support prototype**, not a production grid planning
  tool.

---

## Next steps

- Renewable generation forecasting, to replace recorded availability in
  dispatch with a genuine prediction
- Region-specific cost and capacity data in place of illustrative figures
- Scheduled, fully automatic retraining, rather than a manually triggered
  refresh
- Always-on hosting to remove first-visit cold-start latency (a real,
  ongoing cost tradeoff, not yet decided)
