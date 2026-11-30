"""
Rule based quality checks (the "classic" QC that met departments use).

These are simple and explainable, so they're a good baseline before ML:
  1. range check       - value outside physically possible limits
  2. missing check     - -999 or NaN from logger
  3. step check        - jump between two hours is too big
  4. persistence check - same value repeated for too long

Limits are rough values for north Indian plains, can be tuned later.
"""

import numpy as np
import pandas as pd

RANGE = {
    "temp_c": (-5, 50),
    "rh_pct": (5, 100),
    "pressure_hpa": (950, 1050),
    "wind_ms": (0, 40),
    "rain_mm": (0, 100),
}

# max allowed change in one hour
MAX_STEP = {
    "temp_c": 5.0,
    "rh_pct": 20.0,
    "pressure_hpa": 3.0,
    "wind_ms": 10.0,
}

# how many hours of identical values before we call it stuck
STUCK_HOURS = 5

SENSORS = list(RANGE)


def check_station(g):
    """Run all checks on one station (rows must be time sorted)."""
    flags = pd.DataFrame(index=g.index)

    for col in SENSORS:
        x = g[col]
        missing = x.isna() | (x == -999)
        lo, hi = RANGE[col]
        out_of_range = ~missing & ((x < lo) | (x > hi))

        flags[f"{col}_missing"] = missing
        flags[f"{col}_range"] = out_of_range

        if col in MAX_STEP:
            clean = x.mask(missing)
            # a spike jumps up AND comes back, so look at both sides
            d_prev = clean.diff().abs()
            d_next = clean.diff(-1).abs()
            flags[f"{col}_step"] = (d_prev > MAX_STEP[col]) & (d_next > MAX_STEP[col])

        if col != "rain_mm":   # rain is legitimately 0 for days
            same = x.diff().fillna(1).eq(0)
            # length of current run of identical values
            run_id = (~same).cumsum()
            run_len = same.groupby(run_id).cumsum() + 1
            run_total = run_len.groupby(run_id).transform("max")
            flags[f"{col}_stuck"] = (run_total >= STUCK_HOURS) & ~missing

    return flags


def apply_rules(df):
    df = df.sort_values(["station", "timestamp"])
    flags = df.groupby("station", group_keys=False).apply(check_station)
    flags = flags.loc[df.index]
    out = df.copy()
    out["rule_flag"] = flags.any(axis=1).astype(int)

    # which rule fired first, handy for the dashboard
    def reason(row):
        hits = [c for c in flags.columns if row[c]]
        return hits[0] if hits else ""
    out["rule_reason"] = flags.apply(reason, axis=1)

    # which sensors failed any check, e.g. "rh_pct;temp_c"
    per_sensor = pd.DataFrame({
        col: flags[[c for c in flags.columns if c.startswith(col + "_")]].any(axis=1)
        for col in SENSORS
    })
    out["rule_sensors"] = per_sensor.apply(
        lambda r: ";".join(c for c in SENSORS if r[c]), axis=1)
    return out
