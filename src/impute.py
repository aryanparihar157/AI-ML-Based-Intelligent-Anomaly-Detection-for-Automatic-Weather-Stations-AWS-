"""
Estimated replacement values for faulty sensor readings.

Only the sensor that was found faulty gets an estimate. The other sensors
at the same station and hour keep their readings. Which sensor is faulty
comes from the rule checks and the spatial check (the `sensor_col`
column, e.g. "rh_pct;temp_c"). A row flagged only by Isolation Forest
names no sensor, so nothing is replaced there.

How a value is estimated:
  - short gaps (up to 6 hours): interpolate the station's own clean readings
  - longer faults (like drift): station's usual value for that hour
    + how the other stations moved compared with their own usual level

These are estimates, not recovered true values. The original reading is
always kept next to the estimate.
"""

import numpy as np
import pandas as pd

SENSORS = ["temp_c", "rh_pct", "pressure_hpa", "wind_ms"]


def _neighbour_estimate(wide):
    """wide: time x station, faulty values already NaN."""
    hour = wide.index.hour
    typical = wide.groupby(hour).transform("median")
    centred = wide - typical
    est = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    for st in wide.columns:
        if wide.shape[1] > 1:
            est[st] = typical[st] + centred.drop(columns=st).median(axis=1)
        else:
            est[st] = typical[st]      # one station: fall back to its usual value
    return est


def estimate_replacements(df, sensor_col, max_gap_hours=6):
    """Adds <sensor>_est columns. A sensor's value changes only on rows
    where sensor_col names that sensor."""
    df = df.sort_values(["station", "timestamp"]).reset_index(drop=True)
    named = df[sensor_col].fillna("").astype(str)
    key = pd.MultiIndex.from_arrays([df.timestamp, df.station])

    for col in SENSORS:
        bad = named.str.split(";").apply(lambda s: col in s)
        clean = df[col].where((df[col] != -999) & df[col].notna() & ~bad)

        own = clean.groupby(df.station).transform(
            lambda s: s.interpolate(limit=max_gap_hours, limit_area="inside")
        )
        wide = clean.set_axis(key).groupby(level=[0, 1]).first().unstack()
        nbr = _neighbour_estimate(wide).stack().reindex(key).to_numpy()

        est = own.fillna(pd.Series(nbr, index=df.index))
        if col == "wind_ms":
            est = est.clip(lower=0)
        df[f"{col}_est"] = np.where(bad, est.round(2), df[col])

    return df
