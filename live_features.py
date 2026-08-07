"""
live_features.py — builds ONE model-ready feature row from LIVE data, for a given
region and horizon, at real current time.

Every function below marked "VERBATIM" is copied exactly from
Notebook_for_Pavan_P__18_.ipynb (cells 18, 20, 24, 26, 28) — do not edit these
without re-syncing both copies, and re-run verify_against_snapshot() (bottom of
this file) after any change to prove live and training features still match.

The one deliberate DIFFERENCE from the notebook is build_live_row(), which
replaces build_supervised(). build_supervised()'s .dropna() runs across
history + target-hour features + y together — and y (future demand) is exactly
what's unknown at serve time, so that dropna silently discards the one row we
want. build_live_row() drops on feature completeness only, never on y.
"""
import numpy as np
import pandas as pd
import requests
import time

try:
    import holidays as holidays_lib
except ImportError:
    holidays_lib = None

# ---- Constants — verbatim from the notebook's config cell (cell 8) ----
LAG_HOURS = [1, 24, 48, 168]
ROLLING_WINDOWS = [24, 168]
DEGREE_HOUR_BASE_C = 18.0
TARGET_COL = "demand_mwh"

WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_speed_100m",
    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "cloud_cover", "precipitation",
]

# VERBATIM from cell 26.
TARGET_HOUR_BASE = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_speed_100m",
    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "cloud_cover", "precipitation",
    "hour", "dow", "month", "doy", "is_weekend", "is_holiday", "is_business_hour",
    "temp_anomaly", "wind_anomaly",
]

OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
EIA_BASE = "https://api.eia.gov/v2"
EIA_REGION_ROUTE = "electricity/rto/region-data/data/"

MAX_HISTORY_HOURS = max(LAG_HOURS + ROLLING_WINDOWS)  # 168 — how far back features look


# =============================================================================
# 1. LIVE DATA FETCHERS
# =============================================================================
def fetch_live_weather(weather_points, hours_ahead=192, max_retries=3, past_days=3):
    """weather_points: [{"lat":, "lon":, "weight":}, ...] for one region.
    Returns an hourly, UTC-indexed DataFrame of weighted-average weather,
    covering `past_days` days back through `hours_ahead` hours forward.

    past_days matters for SHORT horizons specifically: demand data lags "now"
    by a few hours (EIA's publication delay), while forecast-only weather used
    to start exactly at "now" — leaving a gap short horizons could fall into
    entirely (a 1h-ahead row needs demand near "now" AND weather near "now",
    and if weather didn't reach back far enough, no row satisfies both at
    once). past_days=3 gives comfortable margin above any lag actually
    observed so far.
    """
    frames = []
    for pt in weather_points:
        params = {
            "latitude": pt["lat"], "longitude": pt["lon"],
            "hourly": ",".join(WEATHER_VARS),
            "forecast_days": max(2, (hours_ahead // 24) + 2),
            "past_days": past_days,
            "timezone": "UTC",
        }
        for attempt in range(max_retries):
            resp = requests.get(OPEN_METEO_FORECAST, params=params, timeout=20)
            if resp.status_code == 200:
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
            else:
                resp.raise_for_status()
        else:
            raise RuntimeError(f"[live_features] weather fetch failed after {max_retries} tries")

        hourly = resp.json().get("hourly", {})
        df = pd.DataFrame(hourly)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time")
        frames.append(df * pt["weight"])

    return sum(frames)


def fetch_eia_dayahead_forecast(eia_respondent, api_key, hours_ahead=48, hours_back=72):
    """Returns an hourly Series of EIA's OWN published day-ahead demand forecast,
    covering `hours_back` before now through `hours_ahead` forward.

    hours_back matters specifically because EIA's publication lag varies by
    respondent, sometimes substantially: measured directly, CISO's most recent
    published point trailed real time by under an hour, while ERCO's trailed by
    over 24 hours. A forward-only query (the original design) caught nothing at
    all for ERCO — not "missing this hour," genuinely zero rows returned.
    hours_back=72 gives comfortable margin above the worst lag observed so far."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours_back)
    end = now + timedelta(hours=hours_ahead)

    params = {
        "api_key": api_key, "frequency": "hourly", "data[0]": "value",
        "facets[respondent][]": eia_respondent, "facets[type][]": "DF",
        "start": start.strftime("%Y-%m-%dT%H"), "end": end.strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period", "sort[0][direction]": "asc", "length": 5000,
    }
    resp = requests.get(EIA_BASE + "/" + EIA_REGION_ROUTE, params=params, timeout=20)
    resp.raise_for_status()
    rows = resp.json().get("response", {}).get("data", [])
    if not rows:
        raise RuntimeError(f"[live_features] no EIA day-ahead forecast returned for {eia_respondent}")
    df = pd.DataFrame(rows)
    df["period"] = pd.to_datetime(df["period"], utc=True)
    s = df.set_index("period")["value"].astype(float).sort_index()
    s.name = "eia_forecast_mwh"
    return s


def fetch_recent_demand(eia_respondent, api_key, lookback_hours=400):
    """Returns an hourly Series of actual demand_mwh, most recent `lookback_hours`."""
    from datetime import datetime, timedelta, timezone
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=lookback_hours)

    params = {
        "api_key": api_key, "frequency": "hourly", "data[0]": "value",
        "facets[respondent][]": eia_respondent, "facets[type][]": "D",
        "start": start.strftime("%Y-%m-%dT%H"), "end": end.strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period", "sort[0][direction]": "asc", "length": 5000,
    }
    resp = requests.get(EIA_BASE + "/" + EIA_REGION_ROUTE, params=params, timeout=20)
    resp.raise_for_status()
    rows = resp.json().get("response", {}).get("data", [])
    if not rows:
        raise RuntimeError(f"[live_features] no recent EIA demand data returned for {eia_respondent}")

    df = pd.DataFrame(rows)
    df["period"] = pd.to_datetime(df["period"], utc=True)
    s = df.set_index("period")["value"].astype(float).sort_index()
    s.name = TARGET_COL
    return s


# =============================================================================
# 2. CALENDAR — VERBATIM logic from cell 20 (_holiday_calendar), adapted only
#    to take an existing index rather than building one from start/end.
# =============================================================================
def _holiday_calendar(subdiv, years):
    if holidays_lib is None:
        return set()
    try:
        cal = holidays_lib.US(years=years, subdiv=subdiv)
    except Exception:
        cal = holidays_lib.US(years=years)
    return set(cal.keys())


def build_calendar_live(tz, holiday_subdiv, index_utc):
    local = index_utc.tz_convert(tz)
    years = sorted(set(local.year.tolist()))
    hol = _holiday_calendar(holiday_subdiv, years)
    local_dates = pd.Series(local.date, index=range(len(local)))
    df = pd.DataFrame({
        "hour": local.hour, "dow": local.dayofweek,
        "month": local.month, "doy": local.dayofyear,
        "is_weekend": (local.dayofweek >= 5).astype(int),
        "is_holiday": local_dates.isin(hol).astype(int).values,
    }, index=index_utc)
    df["is_business_hour"] = ((df["hour"].between(8, 18)) &
                              (df["is_weekend"] == 0) & (df["is_holiday"] == 0)).astype(int)
    return df


# =============================================================================
# 3. FEATURE ENGINEERING — VERBATIM from cell 26. Do not modify without
#    re-syncing the notebook copy.
# =============================================================================
def add_calendar_cyclical(df):
    out = df.copy()
    if "hour" in out:
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    if "dow" in out:
        out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7)
        out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)
    if "doy" in out:
        out["doy_sin"] = np.sin(2 * np.pi * out["doy"] / 365.25)
        out["doy_cos"] = np.cos(2 * np.pi * out["doy"] / 365.25)
    return out


def add_weather_features(df, base_c=DEGREE_HOUR_BASE_C):
    out = df.copy()
    if "temperature_2m" in out:
        out["temp_sq"] = out["temperature_2m"] ** 2
        out["cooling_degree_hours"] = (out["temperature_2m"] - base_c).clip(lower=0)
        out["heating_degree_hours"] = (base_c - out["temperature_2m"]).clip(lower=0)
    if "wind_speed_100m" in out:
        out["wind_cubed"] = out["wind_speed_100m"] ** 3
    elif "wind_speed_10m" in out:
        out["wind_cubed"] = out["wind_speed_10m"] ** 3
    return out


def add_interactions(df):
    out = df.copy()
    if "cooling_degree_hours" in out and "hour" in out:
        out["cdh_x_hour"] = out["cooling_degree_hours"] * out["hour"]
    if "is_weekend" in out and "hour" in out:
        out["weekend_x_hour"] = out["is_weekend"] * out["hour"]
    return out


def add_demand_history(df, target=TARGET_COL, lags=LAG_HOURS, windows=ROLLING_WINDOWS):
    out = df.copy()
    hist_cols = []
    if target not in out.columns:
        return out, hist_cols
    out["demand_cur"] = out[target]
    hist_cols.append("demand_cur")
    for k in lags:
        name = f"demand_lag_{k}h"
        out[name] = out[target].shift(k)
        hist_cols.append(name)
    shifted = out[target].shift(1)
    for w in windows:
        r = shifted.rolling(window=w, min_periods=max(2, w // 4))
        for stat in ("mean", "std", "min", "max"):
            name = f"demand_roll{w}_{stat}"
            out[name] = getattr(r, stat)()
            hist_cols.append(name)
    return out, hist_cols


def engineer(df):
    """VERBATIM copy of the notebook's engineer(). Returns (frame, hist_cols, target_hour_cols)."""
    out = add_calendar_cyclical(df)
    out = add_weather_features(out)
    out = add_interactions(out)
    out, hist_cols = add_demand_history(out)
    engineered_hour = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
                       "temp_sq", "cooling_degree_hours", "heating_degree_hours",
                       "wind_cubed", "cdh_x_hour", "weekend_x_hour"]
    target_hour_cols = [c for c in (TARGET_HOUR_BASE + engineered_hour) if c in out.columns]
    return out, hist_cols, target_hour_cols


# =============================================================================
# 4. NOAA NORMALS — VERBATIM logic from cell 24's attach_normals(), adapted to
#    take the normals table directly (baked into the bundle) instead of a DB query.
# =============================================================================
def attach_normals_live(df, tz, normals_df):
    if normals_df is None or normals_df.empty:
        df["temp_anomaly"] = np.nan
        df["wind_anomaly"] = np.nan
        return df
    local = df.index.tz_convert(tz)
    keys = pd.DataFrame({"month": np.asarray(local.month, dtype=int),
                         "day": np.asarray(local.day, dtype=int),
                         "hour": np.asarray(local.hour, dtype=int)}, index=df.index)
    norm_cols = [c for c in ["normal_temp", "normal_dewpoint", "normal_wind_speed",
                             "normal_cloud", "normal_pressure"] if c in normals_df.columns]
    merged = keys.merge(normals_df[["month", "day", "hour", *norm_cols]],
                        on=["month", "day", "hour"], how="left")
    merged.index = df.index
    for c in norm_cols:
        df[c] = merged[c].values
    df["temp_anomaly"] = (df["temperature_2m"] - df["normal_temp"]
                          if "temperature_2m" in df and "normal_temp" in df else np.nan)
    df["wind_anomaly"] = (df["wind_speed_10m"] - df["normal_wind_speed"]
                          if "wind_speed_10m" in df and "normal_wind_speed" in df else np.nan)
    return df


# =============================================================================
# 5. THE SAFE SERVE-TIME ROW BUILDER — the fix for the earlier KeyError.
#    Mirrors build_supervised()'s shift logic exactly, but never requires y.
# =============================================================================
def build_live_row(frame, horizon, history_cols, target_hour_cols):
    th = frame[target_hour_cols].shift(-horizon).add_suffix(f"_t+{horizon}")
    hist = frame[history_cols]
    X = pd.concat([hist, th], axis=1).dropna()
    if X.empty:
        raise RuntimeError(
            f"no complete feature row available for horizon {horizon}h — need weather "
            f"{horizon}h ahead and demand history {MAX_HISTORY_HOURS}h back")
    return X.iloc[[-1]]


# =============================================================================
# 6. MAIN ENTRY POINT
# =============================================================================
def build_live_feature_row(region, horizon, region_cfg, eia_api_key, normals_df, selected_features):
    """Fetch live weather + recent demand, engineer identically to training,
    and return ONE row with columns == selected_features, in order."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    lookback_hours = MAX_HISTORY_HOURS + 24  # margin above the 168h a rolling window needs

    # Build the shared index FIRST (spans past for demand lags + future for the
    # target-hour weather shift) — then reindex both live sources onto it.
    # This matters: weather_df's own index only points forward from "now", so
    # merging it directly would leave no rows at all for historical demand.
    full_index = pd.date_range(now - pd.Timedelta(hours=lookback_hours),
                                now + pd.Timedelta(hours=horizon + 4),
                                freq="h", tz="UTC")

    weather_df = fetch_live_weather(region_cfg["weather_points"], hours_ahead=horizon + 24)
    demand_series = fetch_recent_demand(region_cfg["eia_respondent"], eia_api_key,
                                         lookback_hours=lookback_hours + 24)

    frame = pd.DataFrame(index=full_index)
    for c in weather_df.columns:
        frame[c] = weather_df[c].reindex(full_index)
    frame[TARGET_COL] = demand_series.reindex(full_index)

    cal = build_calendar_live(region_cfg["tz"], region_cfg.get("holiday_subdiv"), full_index)
    for c in cal.columns:
        frame[c] = cal[c]

    frame = attach_normals_live(frame, region_cfg["tz"], normals_df)

    engineered, hist_cols, target_hour_cols = engineer(frame)
    X_full = build_live_row(engineered, horizon, hist_cols, target_hour_cols)

    missing = [f for f in selected_features if f not in X_full.columns]
    if missing:
        raise RuntimeError(f"engineered row is missing {len(missing)} expected feature(s): {missing}")
    return X_full[selected_features]


# =============================================================================
# 7. PARITY CHECK — run this IN THE NOTEBOOK (not the app) before trusting any
#    of the above. Confirms this module's engineering matches training exactly
#    by comparing against a real historical row already in BUNDLES.
# =============================================================================
def verify_against_snapshot(region, horizon, bundles_row, engineered_row_from_this_module):
    """bundles_row: BUNDLES[region][horizon]["X_test"][feats].iloc[[-1]] (or any
    known-good row). engineered_row_from_this_module: this module's output for
    the SAME timestamp. Prints a column-by-column diff; raises if any differ
    beyond floating-point tolerance."""
    a = bundles_row.iloc[0]
    b = engineered_row_from_this_module.iloc[0]
    mismatches = []
    for col in a.index:
        if col not in b.index:
            mismatches.append((col, a[col], "MISSING"))
            continue
        if not np.isclose(a[col], b[col], rtol=1e-6, atol=1e-6):
            mismatches.append((col, a[col], b[col]))
    if mismatches:
        print(f"MISMATCH in {len(mismatches)}/{len(a)} columns:")
        for col, av, bv in mismatches:
            print(f"  {col:30s}  notebook={av}   live_features={bv}")
        raise AssertionError("live_features does NOT match training — do not use until fixed")
    print(f"MATCH — all {len(a)} columns agree for {region} {horizon}h. Safe to use.")