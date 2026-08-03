"""
app.py — Flask app for the grid demand forecast + dispatch optimizer.

Loads the model bundle at startup and keeps it warm in memory. Two modes,
selected automatically by whether GCS_BUCKET is set:

  - GCS_BUCKET set:     downloads the bundle from Cloud Storage, then a
                        background thread re-checks every RELOAD_INTERVAL_
                        SECONDS and hot-swaps in a newer version with NO
                        redeploy needed. This is what "retrain -> live" uses.
  - GCS_BUCKET unset:   loads once from MODEL_PATH (local file / the copy
                        baked into the Docker image) — unchanged from before,
                        so local dev and the existing deploy keep working
                        exactly as already tested.
"""
import os
import threading
import time
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

from optimizer import cheapest_mix, carbon_sweep

MODEL_PATH = os.environ.get("MODEL_PATH", "model/grid_forecast_models.joblib")
GCS_BUCKET = os.environ.get("GCS_BUCKET")                      # unset = GCS mode OFF
GCS_BLOB_NAME = os.environ.get("GCS_BLOB_NAME", "grid_forecast_models.joblib")
RELOAD_INTERVAL_SECONDS = int(os.environ.get("RELOAD_INTERVAL_SECONDS", "300"))  # 5 min

app = Flask(__name__)

BUNDLE = None
LOAD_ERROR = None
_last_gcs_updated = None   # tracks which GCS version we've currently loaded


def _download_from_gcs():
    """Downloads the bundle from GCS to MODEL_PATH. Returns the blob's updated timestamp."""
    from google.cloud import storage
    client = storage.Client()
    blob = client.bucket(GCS_BUCKET).blob(GCS_BLOB_NAME)
    blob.reload()   # fetch fresh metadata (size, updated time) before downloading
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    blob.download_to_filename(MODEL_PATH)
    return blob.updated


def _load_bundle_once():
    """Loads (or reloads) the bundle. Swaps BUNDLE only after a successful load,
    so a bad reload attempt can never wipe out a good, already-running bundle."""
    global BUNDLE, LOAD_ERROR, _last_gcs_updated
    try:
        new_updated = _download_from_gcs() if GCS_BUCKET else None
        new_bundle = joblib.load(MODEL_PATH)
        BUNDLE = new_bundle          # single reference swap — see note on thread-safety below
        LOAD_ERROR = None
        _last_gcs_updated = new_updated
        source = f"GCS (updated {new_updated})" if GCS_BUCKET else "local file"
        print(f"[bundle] loaded successfully — {source}")
    except Exception as e:  # noqa: BLE001 — report ANY load failure, never crash the process
        if BUNDLE is None:   # only record the error if we have NOTHING usable loaded yet
            LOAD_ERROR = f"{type(e).__name__}: {e}"
        print(f"[bundle] load FAILED ({type(e).__name__}: {e}) — "
              f"{'keeping previous bundle' if BUNDLE is not None else 'no bundle available'}")


def _background_reload_loop():
    """Only runs when GCS_BUCKET is set. Polls for a newer object and hot-swaps it in."""
    from google.cloud import storage
    client = storage.Client()
    while True:
        time.sleep(RELOAD_INTERVAL_SECONDS)
        try:
            blob = client.bucket(GCS_BUCKET).blob(GCS_BLOB_NAME)
            blob.reload()
            if _last_gcs_updated is None or blob.updated > _last_gcs_updated:
                print(f"[bundle] newer version found on GCS ({blob.updated}) — reloading")
                _load_bundle_once()
        except Exception as e:  # noqa: BLE001 — a failed check must never crash the watcher thread
            print(f"[bundle] background check failed ({type(e).__name__}: {e}) — will retry next interval")


_load_bundle_once()   # initial load, synchronous — the app won't accept traffic until this runs

if GCS_BUCKET:
    threading.Thread(target=_background_reload_loop, daemon=True).start()

REGIONS = BUNDLE["regions"] if BUNDLE else []
HORIZONS = BUNDLE["horizons"] if BUNDLE else []


# ---- Helpers -------------------------------------------------------------
def _bad_request(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code


def _validate_region_horizon(region, horizon):
    if region not in REGIONS:
        return _bad_request(f"unknown region '{region}' — choose one of {REGIONS}")
    if horizon not in HORIZONS:
        return _bad_request(f"unknown horizon '{horizon}' — choose one of {HORIZONS}")
    return None


def _get_feature_row(region, horizon, override_features=None):
    """Return (X, origin) — a single-row DataFrame ready for model.predict(), and
    the origin timestamp (None for the live-override path).

    Uses the caller-supplied feature dict if given (the "live forecast" path);
    otherwise falls back to the stored snapshot row (the self-contained default).
    """
    feats = BUNDLE["selected_by_horizon"][horizon]

    if override_features is not None:
        missing = [f for f in feats if f not in override_features]
        if missing:
            raise ValueError(f"missing {len(missing)} required feature(s): {missing}")
        X = pd.DataFrame([[float(override_features[f]) for f in feats]], columns=feats)
        return X, None

    snap = BUNDLE["snapshot"][region][horizon]
    return snap["X_row"][feats], snap["origin"]


def _get_quantiles(region, horizon):
    """Return (P05_model, P50_model, P95_model, widen), or (None, None, None, None)
    if this region/horizon has no calibrated interval available.

    Handles BOTH bundle shapes:
      - q_models[region][horizon]["P05"/"P50"/"P95"]   (nested by horizon — safe
        for any horizon present)
      - q_models[region]["P05"/"P50"/"P95"]             (flat — built for ONE
        horizon only). Flat quantile models are trained to predict a specific
        horizon's error distribution; applying them to a DIFFERENT horizon would
        silently produce a confidently wrong interval, which is worse than no
        interval at all. So the flat shape is only trusted for QUANTILE_HORIZON
        (the horizon it was actually built for in the notebook).
    """
    QUANTILE_HORIZON = 24  # the only horizon quantile models were built for (flat-shape bundles)

    qm_region = BUNDLE.get("q_models", {}).get(region)
    cal_region = BUNDLE.get("calibration", {}).get(region)
    if qm_region is None:
        return None, None, None, None

    if horizon in qm_region:                                   # nested-by-horizon: trust any horizon present
        qm = qm_region[horizon]
        widen = cal_region.get(horizon, 0.0) if isinstance(cal_region, dict) else (cal_region or 0.0)
    elif all(k in qm_region for k in ("P05", "P50", "P95")):    # flat by region
        if horizon != QUANTILE_HORIZON:
            return None, None, None, None                      # don't misapply to another horizon
        qm = qm_region
        widen = cal_region if not isinstance(cal_region, dict) else 0.0
    else:
        return None, None, None, None

    return qm.get("P05"), qm.get("P50"), qm.get("P95"), (widen or 0.0)


def _forecast(region, horizon, override_features=None):
    """Point forecast + optional 90% interval. Returns a dict."""
    X, origin = _get_feature_row(region, horizon, override_features)

    point = float(BUNDLE["es_models"][region][horizon].predict(X)[0])
    out = {"ok": True, "region": region, "horizon_h": horizon,
           "forecast_mwh": round(point)}
    if origin is not None:
        out["origin"] = origin
        out["target"] = str(pd.to_datetime(origin) + pd.Timedelta(hours=horizon))

    p05_m, p50_m, p95_m, widen = _get_quantiles(region, horizon)
    if p05_m is not None:
        out["p05"] = round(float(p05_m.predict(X)[0]) - widen)
        out["p95"] = round(float(p95_m.predict(X)[0]) + widen)
    else:
        out["interval_note"] = f"no calibrated interval available for {region} {horizon}h"

    # Snapshot freshness — honest about what "now" this prediction is actually based on.
    versions = BUNDLE.get("versions", {})
    out["snapshot_exported_utc"] = versions.get("exported_utc")

    # Model health (drift status), baked in at export time — see notebook cell.
    health = BUNDLE.get("drift_status", {}).get(region, {}).get(horizon)
    out["model_health"] = health  # {"level","ratio","recent_mae","normal_mae"} or None
    return out


# ---- Routes ----------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", regions=REGIONS, horizons=HORIZONS,
                            load_error=LOAD_ERROR)


@app.route("/health")
def health():
    return jsonify({"ok": BUNDLE is not None, "error": LOAD_ERROR,
                     "regions": REGIONS, "horizons": HORIZONS,
                     "versions": BUNDLE.get("versions") if BUNDLE else None})


@app.route("/api/model-health")
def api_model_health():
    if BUNDLE is None:
        return _bad_request(f"model bundle failed to load: {LOAD_ERROR}", 500)
    return jsonify({"ok": True,
                     "snapshot_exported_utc": BUNDLE.get("versions", {}).get("exported_utc"),
                     "drift_status": BUNDLE.get("drift_status", {})})


@app.route("/predict", methods=["POST"])
def predict():
    if BUNDLE is None:
        return _bad_request(f"model bundle failed to load: {LOAD_ERROR}", 500)

    region = request.form.get("region")
    try:
        horizon = int(request.form.get("horizon", 0))
        carbon_price = float(request.form.get("carbon_price", 0))
    except (TypeError, ValueError):
        return _bad_request("horizon and carbon_price must be numbers")

    err = _validate_region_horizon(region, horizon)
    if err:
        return err

    fc = _forecast(region, horizon)
    avail = BUNDLE["avail"].get(region, {"wind": 0.0, "solar": 0.0})
    mix, cost, carbon, status = cheapest_mix(
        fc["forecast_mwh"], avail, region,
        BUNDLE["generators"], BUNDLE["dispatch_cap"], carbon_price)
    sweep = carbon_sweep(fc["forecast_mwh"], avail, region,
                          BUNDLE["generators"], BUNDLE["dispatch_cap"])

    return jsonify({"ok": True, "forecast": fc,
                     "dispatch": {"mix": mix, "cost": cost, "carbon": carbon,
                                  "status": status, "carbon_price": carbon_price},
                     "sweep": sweep,
                     "avail": avail})


@app.route("/api/forecast", methods=["POST"])
def api_forecast():
    if BUNDLE is None:
        return _bad_request(f"model bundle failed to load: {LOAD_ERROR}", 500)
    data = request.get_json(silent=True) or {}
    region, horizon = data.get("region"), data.get("horizon")
    err = _validate_region_horizon(region, horizon)
    if err:
        return err
    try:
        result = _forecast(region, horizon, override_features=data.get("features"))
    except ValueError as e:
        return _bad_request(str(e))
    return jsonify(result)


@app.route("/api/dispatch", methods=["POST"])
def api_dispatch():
    if BUNDLE is None:
        return _bad_request(f"model bundle failed to load: {LOAD_ERROR}", 500)
    data = request.get_json(silent=True) or {}
    region = data.get("region")
    if region not in REGIONS:
        return _bad_request(f"unknown region '{region}' — choose one of {REGIONS}")
    try:
        demand = float(data["demand_mwh"])
    except (KeyError, TypeError, ValueError):
        return _bad_request("demand_mwh (number) is required")

    avail = {"wind": float(data.get("wind", 0.0)), "solar": float(data.get("solar", 0.0))}
    carbon_price = float(data.get("carbon_price", 0.0))
    mix, cost, carbon, status = cheapest_mix(
        demand, avail, region, BUNDLE["generators"], BUNDLE["dispatch_cap"], carbon_price)
    return jsonify({"ok": True, "region": region, "demand_mwh": demand,
                     "mix": mix, "cost": cost, "carbon": carbon, "status": status})


# ---------------------------------------------------------------------------
# LIVE forecast route — genuinely fetches current data instead of using the
# stored snapshot. Requires EIA_API_KEY as an environment variable, and the
# bundle's region_config/noaa_normals keys (added by the notebook's export cell).
# ---------------------------------------------------------------------------
@app.route("/api/forecast-live", methods=["POST"])
def api_forecast_live():
    if BUNDLE is None:
        return _bad_request(f"model bundle failed to load: {LOAD_ERROR}", 500)

    import os as _os
    import live_features as lf

    data = request.get_json(silent=True) or {}
    region, horizon = data.get("region"), data.get("horizon")
    err = _validate_region_horizon(region, horizon)
    if err:
        return err

    eia_key = _os.environ.get("EIA_API_KEY")
    if not eia_key:
        return _bad_request(
            "EIA_API_KEY is not set — live mode needs it for recent demand history. "
            "Falling back to /api/forecast (snapshot) is recommended until this is configured.", 503)

    region_cfg = BUNDLE.get("region_config", {}).get(region)
    if region_cfg is None:
        return _bad_request(
            f"no weather-point config baked into the bundle for '{region}' — "
            "re-export the bundle with region_config included.", 500)

    try:
        normals_df = BUNDLE.get("noaa_normals", {}).get(region)
        feats = BUNDLE["selected_by_horizon"][horizon]
        X = lf.build_live_feature_row(region, horizon, region_cfg, eia_key, normals_df, feats)
    except NotImplementedError as e:
        return _bad_request(f"live forecasting is not yet implemented: {e}", 501)
    except Exception as e:  # noqa: BLE001 — live calls can fail in many ways; report clearly
        return _bad_request(f"live forecast failed ({type(e).__name__}): {e} "
                             f"— falling back to /api/forecast (snapshot) is recommended", 502)

    point = float(BUNDLE["es_models"][region][horizon].predict(X)[0])
    # Use the REAL origin the row was built for — not a fresh now() — since the
    # actual origin can trail "now" by the EIA publication lag (proven in testing).
    origin = X.index[0]
    out = {"ok": True, "region": region, "horizon_h": horizon,
           "forecast_mwh": round(point),
           "origin": str(origin), "target": str(origin + pd.Timedelta(hours=horizon)),
           "mode": "live"}

    p05_m, p50_m, p95_m, widen = _get_quantiles(region, horizon)
    if p05_m is not None:
        out["p05"] = round(float(p05_m.predict(X)[0]) - widen)
        out["p95"] = round(float(p95_m.predict(X)[0]) + widen)

    # Recent real demand history, for charting "history -> forecast" together.
    # Separate, short fetch purely for display — non-fatal if it fails, since
    # the forecast itself doesn't depend on it.
    try:
        recent = lf.fetch_recent_demand(region_cfg["eia_respondent"], eia_key, lookback_hours=72)
        out["recent_history"] = [{"ts": str(ts), "demand_mwh": round(float(v))}
                                  for ts, v in recent.items()]
    except Exception:
        out["recent_history"] = []

    # Dispatch + carbon, using the LIVE demand figure. Renewable AVAILABILITY
    # still comes from the snapshot (no live renewable forecast exists) —
    # stated explicitly in the response so the UI can be honest about it.
    carbon_price = float(data.get("carbon_price", 0.0))
    avail = BUNDLE["avail"].get(region, {"wind": 0.0, "solar": 0.0})
    mix, cost, carbon, status = cheapest_mix(out["forecast_mwh"], avail, region,
                                              BUNDLE["generators"], BUNDLE["dispatch_cap"], carbon_price)
    clean_sources = {"wind", "solar", "hydro", "nuclear"}
    clean_mwh = sum(v for k, v in mix.items() if k in clean_sources)
    total_mwh = sum(mix.values()) or 1.0
    out["dispatch"] = {"mix": mix, "cost": cost, "carbon": carbon, "status": status,
                        "carbon_price": carbon_price,
                        "clean_pct": round(100 * clean_mwh / total_mwh, 1)}
    out["avail_is_snapshot"] = True  # explicit flag: availability is NOT live

    # Pre-solved sweep across a range of carbon prices, so the UI slider can snap
    # between real optimizer results instantly — no extra network calls, and no
    # second implementation of the dispatch logic in JavaScript.
    sweep_prices = (0, 10, 25, 40, 60, 80, 100, 140, 200)
    live_sweep = carbon_sweep(out["forecast_mwh"], avail, region,
                               BUNDLE["generators"], BUNDLE["dispatch_cap"], prices=sweep_prices)
    for row in live_sweep:
        row_total = sum(row["mix"].values()) or 1.0
        row_clean = sum(v for k, v in row["mix"].items() if k in clean_sources)
        row["clean_pct"] = round(100 * row_clean / row_total, 1)
    out["live_sweep"] = live_sweep

    return jsonify(out)


if __name__ == "__main__":
    # debug=True must NEVER run in production — it exposes an interactive,
    # PIN-protected code-execution console on any unhandled error. Controlled
    # by an env var so it defaults safely OFF; gunicorn (your Procfile) never
    # calls this at all, but this guards against ever running the file directly
    # on a real server by mistake. threaded=True lets local testing actually
    # exercise concurrent requests instead of silently queuing them one at a time.
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, threaded=True, port=int(os.environ.get("PORT", 5000)))