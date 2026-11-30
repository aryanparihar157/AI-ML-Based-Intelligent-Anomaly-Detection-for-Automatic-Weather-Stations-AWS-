"""
Synthetic data for Automatic Weather Stations (AWS).

We don't have real station data yet, so this script makes hourly readings
for a few stations and then plants faults in them. Because we plant the
faults ourselves we know exactly where they are, which lets us measure
how good each detection method is.

Sensors: temperature, relative humidity, pressure, wind speed, rainfall.

Fault types we inject (based on common AWS sensor problems):
    spike   - single bad reading, way off from neighbours
    stuck   - sensor freezes and repeats the same value for hours
    drift   - slow calibration drift, value creeps away from truth
    dropout - logger sends -999 / missing values
    noise   - sensor goes noisy for a stretch (loose wire etc.)
"""

import argparse
import numpy as np
import pandas as pd

# name, base temp (C), daily temp swing, base pressure (hPa), base humidity, altitude (m)
STATIONS = [
    ("STN01_Phagwara",  26.0, 9.0, 1006.0, 62, 245),
    ("STN02_Jalandhar", 26.5, 9.5, 1005.5, 60, 228),
    ("STN03_Ludhiana",  27.0, 10.0, 1005.0, 58, 244),
    ("STN04_Amritsar",  25.5, 10.5, 1006.5, 61, 234),
    ("STN05_Hoshiarpur", 24.5, 8.5, 1003.0, 66, 296),
    ("STN06_Pathankot", 23.5, 8.0, 999.0, 68, 331),
]

SENSORS = ["temp_c", "rh_pct", "pressure_hpa", "wind_ms", "rain_mm"]


def make_station(rng, name, t_base, t_swing, p_base, rh_base, alt, times, shared):
    n = len(times)
    hour = times.hour.values
    doy = times.dayofyear.values

    # seasonal cooling from Aug to Nov, roughly
    season = -9.0 * (doy - doy[0]) / (doy[-1] - doy[0])

    # daily cycle, warmest around 3pm
    daily = t_swing / 2 * np.cos(2 * np.pi * (hour - 15) / 24)

    # small autocorrelated noise so it doesn't look too clean
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.85 * ar[i - 1] + rng.normal(0, 0.35)

    # stations share regional weather (shared) plus their own bit
    temp = t_base + season + daily + 1.2 * shared["temp"] + ar

    # humidity goes opposite to temperature during the day
    rh = rh_base - 1.8 * daily + 6 * shared["wet"] + rng.normal(0, 2.0, n)

    # pressure: regional systems + small twice-daily tide
    tide = 0.8 * np.cos(4 * np.pi * (hour - 10) / 24)
    pressure = p_base + shared["press"] + tide + rng.normal(0, 0.15, n)

    # wind: gamma distributed, a bit stronger in the afternoon
    wind = rng.gamma(2.0, 1.1, n) * (1 + 0.3 * np.cos(2 * np.pi * (hour - 14) / 24))

    # rain: only during regional wet spells, mostly zero
    rain = np.where(
        (shared["wet"] > 0.9) & (rng.random(n) < 0.45),
        rng.exponential(2.5, n),
        0.0,
    )
    # rain cools things down and bumps humidity
    temp -= 0.4 * rain
    rh += 2.5 * rain

    rh = np.clip(rh, 8, 100)

    return pd.DataFrame({
        "timestamp": times,
        "station": name,
        "altitude_m": alt,
        "temp_c": temp.round(2),
        "rh_pct": rh.round(1),
        "pressure_hpa": pressure.round(2),
        "wind_ms": wind.round(2),
        "rain_mm": rain.round(1),
    })


def shared_weather(rng, n):
    """Regional signals that all stations feel (fronts, wet spells)."""
    def smooth_walk(scale, keep):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = keep * x[i - 1] + rng.normal(0, scale)
        return x

    return {
        "temp": smooth_walk(0.25, 0.98),
        "press": smooth_walk(0.35, 0.985),
        "wet": smooth_walk(0.12, 0.97),
    }


def inject_faults(rng, df, rate=1.0):
    """Plant faults in a station's data. Returns df with label columns."""
    df = df.copy()
    n = len(df)
    df["is_anomaly"] = 0
    df["anomaly_type"] = "none"
    df["anomaly_sensor"] = "none"

    def mark(idx, kind, sensor):
        df.loc[df.index[idx], "is_anomaly"] = 1
        df.loc[df.index[idx], "anomaly_type"] = kind
        df.loc[df.index[idx], "anomaly_sensor"] = sensor

    def free_window(length):
        # pick a start where nothing is already planted
        for _ in range(50):
            s = rng.integers(48, n - length - 1)
            if df["is_anomaly"].iloc[s - 3:s + length + 3].sum() == 0:
                return s
        return None

    # how many of each per station (scaled by rate)
    counts = {"spike": 14, "stuck": 4, "drift": 2, "dropout": 5, "noise": 3}
    counts = {k: max(1, int(round(v * rate))) for k, v in counts.items()}

    spike_size = {"temp_c": 9, "rh_pct": 30, "pressure_hpa": 12, "wind_ms": 14}

    for _ in range(counts["spike"]):
        s = free_window(1)
        if s is None:
            continue
        col = rng.choice(list(spike_size))
        sign = rng.choice([-1, 1])
        df.loc[df.index[s], col] += sign * spike_size[col] * rng.uniform(0.8, 1.5)
        mark([s], "spike", col)

    for _ in range(counts["stuck"]):
        length = int(rng.integers(6, 20))
        s = free_window(length)
        if s is None:
            continue
        col = rng.choice(["temp_c", "rh_pct", "pressure_hpa", "wind_ms"])
        df.loc[df.index[s:s + length], col] = df[col].iloc[s]
        mark(list(range(s, s + length)), "stuck", col)

    for _ in range(counts["drift"]):
        length = int(rng.integers(72, 168))   # 3 to 7 days
        s = free_window(length)
        if s is None:
            continue
        col = rng.choice(["temp_c", "rh_pct", "pressure_hpa"])
        end_bias = {"temp_c": 4.5, "rh_pct": 15, "pressure_hpa": 5}[col] * rng.choice([-1, 1])
        df.loc[df.index[s:s + length], col] += np.linspace(0, end_bias, length)
        mark(list(range(s, s + length)), "drift", col)

    for _ in range(counts["dropout"]):
        length = int(rng.integers(1, 6))
        s = free_window(length)
        if s is None:
            continue
        col = rng.choice(SENSORS)
        df.loc[df.index[s:s + length], col] = -999.0
        mark(list(range(s, s + length)), "dropout", col)

    for _ in range(counts["noise"]):
        length = int(rng.integers(8, 24))
        s = free_window(length)
        if s is None:
            continue
        col = rng.choice(["temp_c", "rh_pct", "wind_ms"])
        sd = {"temp_c": 3.0, "rh_pct": 10, "wind_ms": 4}[col]
        df.loc[df.index[s:s + length], col] += rng.normal(0, sd, length)
        mark(list(range(s, s + length)), "noise", col)

    df["wind_ms"] = df["wind_ms"].where(df["wind_ms"] == -999, df["wind_ms"].clip(lower=0))
    return df


def generate(days=120, start="2026-08-01", seed=42, rate=1.0, keep_truth=False):
    """keep_truth=True adds true_<sensor> columns with the fault-free values
    (used to check how good the replacement estimates are)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=days * 24, freq="h")
    shared = shared_weather(rng, len(times))

    frames = []
    for st in STATIONS:
        clean = make_station(rng, *st, times, shared)
        faulty = inject_faults(rng, clean, rate)
        if keep_truth:
            for col in SENSORS:
                faulty[f"true_{col}"] = clean[col].values
        frames.append(faulty)

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/aws_synthetic.csv")
    args = ap.parse_args()

    data = generate(days=args.days, seed=args.seed)
    data.to_csv(args.out, index=False)
    print(f"saved {len(data)} rows to {args.out}")
    print(data.groupby("anomaly_type").size())
