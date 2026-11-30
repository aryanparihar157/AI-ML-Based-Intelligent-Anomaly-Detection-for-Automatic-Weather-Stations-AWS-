"""
Feature engineering for the ML models.

Raw values alone aren't enough. A temperature of 30C is normal at 3pm and
weird at 4am. So for every sensor we build features that describe the
reading in context:

  - jump from previous / next hour
  - rolling std over 6 hours (catches noisy sensors)
  - rolling std over 6 hours being ~0 (catches stuck sensors)
  - difference from the median of the OTHER stations at the same time
    (catches drift, since neighbours see the same weather)
  - 24h median of that difference (drift builds up slowly; median so a
    single spike does not drag it)
"""

import numpy as np
import pandas as pd

SENSORS = ["temp_c", "rh_pct", "pressure_hpa", "wind_ms"]


def clean_missing(df):
    """-999 -> NaN, keep a flag, then fill by interpolation per station."""
    df = df.copy()
    for col in SENSORS + ["rain_mm"]:
        miss = df[col].eq(-999) | df[col].isna()
        df[f"{col}_was_missing"] = miss.astype(int)
        df[col] = df[col].mask(miss)
        df[col] = df.groupby("station")[col].transform(
            lambda s: s.interpolate(limit_direction="both")
        )
    return df


def neighbour_residual(df, col):
    """Value minus median of other stations at the same hour,
    with each station's usual offset removed.

    The usual offset is taken per hour of day, because stations have
    different daily swings (a station can be 1C warmer than the others
    at 3pm but not at 5am)."""
    wide = df.pivot(index="timestamp", columns="station", values=col)
    hour = wide.index.hour

    # centre every station on its own typical value for that hour first.
    # otherwise stations with different base values (e.g. pressure at
    # different altitudes) swap places in the median when one goes bad.
    centred = wide - wide.groupby(hour).transform("median")

    res = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    for st in wide.columns:
        others = centred.drop(columns=st).median(axis=1)
        res[st] = centred[st] - others
    return res.stack().rename(f"{col}_nbr_res").reset_index()


def build_features(df):
    df = df.sort_values(["station", "timestamp"]).reset_index(drop=True)
    df = clean_missing(df)

    feats = []
    g = df.groupby("station")
    for col in SENSORS:
        df[f"{col}_d_prev"] = g[col].diff().fillna(0)
        df[f"{col}_d_next"] = g[col].diff(-1).fillna(0)
        df[f"{col}_std6"] = g[col].transform(lambda s: s.rolling(6, min_periods=2).std()).fillna(0)
        feats += [f"{col}_d_prev", f"{col}_d_next", f"{col}_std6"]

        nr = neighbour_residual(df, col)
        df = df.merge(nr, on=["timestamp", "station"], how="left")
        g = df.groupby("station")
        df[f"{col}_nbr_res24"] = g[f"{col}_nbr_res"].transform(
            lambda s: s.rolling(24, min_periods=1).median()
        )
        feats += [f"{col}_nbr_res", f"{col}_nbr_res24"]

    # hour of day as a circle so 23h and 0h are close
    hr = df["timestamp"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hr / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    feats += ["hour_sin", "hour_cos"]

    feats += [f"{c}_was_missing" for c in SENSORS + ["rain_mm"]]
    return df, feats
