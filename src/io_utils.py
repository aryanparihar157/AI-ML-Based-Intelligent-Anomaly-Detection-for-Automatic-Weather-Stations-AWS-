"""
Helpers for reading station files that don't use our exact column names.

Real AWS exports name things differently (temp, Temperature (C), rh, ...),
so uploaded files are mapped onto our standard names first.
"""

import re
import pandas as pd

ALIASES = {
    "timestamp": ["timestamp", "datetime", "date_time", "date", "time", "obs_time"],
    "station": ["station", "station_id", "aws_id", "stn", "site", "station_name"],
    "temp_c": ["temp_c", "temp", "temperature", "air_temp", "air_temperature", "t"],
    "rh_pct": ["rh_pct", "rh", "humidity", "relative_humidity", "hum"],
    "pressure_hpa": ["pressure_hpa", "pressure", "atmospheric_pressure", "pres", "slp", "mslp"],
    "wind_ms": ["wind_ms", "wind", "wind_speed", "ws", "windspeed"],
    "rain_mm": ["rain_mm", "rain", "rainfall", "precip", "precipitation"],
}

REQUIRED = ["timestamp", "temp_c", "rh_pct", "pressure_hpa"]


def _clean(name):
    # "Temperature (C)" -> "temperature"
    name = re.sub(r"\(.*?\)", "", str(name)).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def standardise_columns(df):
    """Rename known aliases to our names. Returns (df, mapping, missing)."""
    cleaned = {_clean(c): c for c in df.columns}
    mapping = {}
    for std, options in ALIASES.items():
        for opt in options:
            if opt in cleaned and cleaned[opt] not in mapping:
                mapping[cleaned[opt]] = std
                break
    out = df.rename(columns=mapping)
    missing = [c for c in REQUIRED if c not in out.columns]

    if "station" not in out.columns:
        out["station"] = "STN_UPLOAD"
    for col in ["wind_ms", "rain_mm"]:
        if col not in out.columns:
            out[col] = 0.0      # not measured -> treat as calm/dry so rules ignore it

    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    for col in ["temp_c", "rh_pct", "pressure_hpa", "wind_ms", "rain_mm"]:
        if col in out.columns:
            # non-numeric text becomes NaN, which the missing check then flags
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out, mapping, missing
