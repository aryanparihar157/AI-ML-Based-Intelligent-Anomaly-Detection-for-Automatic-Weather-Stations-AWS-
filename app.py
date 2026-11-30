"""
Streamlit dashboard for the AWS anomaly detection project.

Run:
    python run_pipeline.py      (only first time, makes results/)
    streamlit run app.py
"""

import json
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from rules import apply_rules

st.set_page_config(page_title="AWS Anomaly Detection", layout="wide")

SENSOR_NAMES = {
    "temp_c": "Temperature (°C)",
    "rh_pct": "Relative humidity (%)",
    "pressure_hpa": "Pressure (hPa)",
    "wind_ms": "Wind speed (m/s)",
    "rain_mm": "Rainfall (mm)",
}
METHODS = {
    "Hybrid (final)": "hybrid_flag",
    "Rule checks": "rule_flag",
    "Spatial check": "spatial_flag",
    "Isolation Forest": "iso_flag",
    "Autoencoder": "ae_flag",
}


@st.cache_data
def load_results():
    if not os.path.exists("results/test_predictions.csv"):
        subprocess.run([sys.executable, "run_pipeline.py"], check=True)
    df = pd.read_csv("results/test_predictions.csv", parse_dates=["timestamp"])
    with open("results/metrics.json") as f:
        metrics = json.load(f)
    return df, metrics


df, metrics = load_results()

st.title("Anomaly Detection for Automatic Weather Stations")
st.caption("Synthetic data from 6 stations in Punjab, hourly. Test period only (last 30% of days).")

# ---------------- sidebar ----------------
st.sidebar.header("Filters")
station = st.sidebar.selectbox("Station", sorted(df.station.unique()),
                               format_func=lambda s: s.split("_", 1)[1])
sensor = st.sidebar.selectbox("Sensor", list(SENSOR_NAMES), format_func=SENSOR_NAMES.get)
method = st.sidebar.selectbox("Detection method", list(METHODS))
show_truth = st.sidebar.checkbox("Show actual faults (ground truth)", value=True)

dmin, dmax = df.timestamp.min().date(), df.timestamp.max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)

flag_col = METHODS[method]
d = df[df.station == station].copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    d = d[(d.timestamp.dt.date >= date_range[0]) & (d.timestamp.dt.date <= date_range[1])]

# ---------------- top numbers ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Readings shown", f"{len(d):,}")
c2.metric("Flagged", int(d[flag_col].sum()))
c3.metric("Actual faults", int(d.is_anomaly.sum()))
caught = d[(d.is_anomaly == 1) & (d[flag_col] == 1)].shape[0]
c4.metric("Faults caught", f"{caught} / {int(d.is_anomaly.sum())}")

# ---------------- main chart ----------------
y = d[sensor].mask(d[sensor] == -999)
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(d.timestamp, y, lw=0.9, color="#333", label=SENSOR_NAMES[sensor])

if show_truth:
    truth = d[(d.is_anomaly == 1) & (d.anomaly_sensor == sensor)]
    ax.scatter(truth.timestamp, truth[sensor].mask(truth[sensor] == -999),
               s=40, facecolors="none", edgecolors="#E69F00", lw=1.2, label="actual fault")

flagged = d[d[flag_col] == 1]
ax.scatter(flagged.timestamp, flagged[sensor].mask(flagged[sensor] == -999),
           s=10, color="#C44E52", label=f"flagged ({method})", zorder=3)

ax.set_ylabel(SENSOR_NAMES[sensor])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
st.pyplot(fig)

st.caption("Note: a flag means the reading row looks wrong. It may be because of a "
           "different sensor at the same station, so switch sensors to see the cause.")

# ---------------- tables ----------------
left, right = st.columns([1.1, 1])

with left:
    st.subheader("Flagged readings")
    cols = ["timestamp", "temp_c", "rh_pct", "pressure_hpa", "wind_ms", "rain_mm",
            "rule_reason", "anomaly_type"]
    st.dataframe(flagged[cols].rename(columns={"anomaly_type": "actual"}),
                 height=320)
    st.download_button("Download flagged rows (CSV)", flagged[cols].to_csv(index=False),
                       file_name=f"flagged_{station}.csv")

with right:
    st.subheader("Model comparison (all stations)")
    m = pd.DataFrame(metrics["overall"]).T
    m.index = ["Rules", "Spatial check", "Isolation Forest", "Autoencoder", "Hybrid"]
    st.dataframe(m)

    st.subheader("Recall by fault type")
    r = pd.DataFrame(metrics["recall_by_type"])
    r.columns = ["Rules", "Spatial", "IForest", "Autoenc.", "Hybrid"]
    st.dataframe(r)

# ---------------- try your own file ----------------
st.divider()
st.subheader("Check your own station file")
st.write("Upload a CSV with columns: timestamp, station, temp_c, rh_pct, pressure_hpa, "
         "wind_ms, rain_mm. The rule checks will run on it. (ML models need a few "
         "stations and some history, so only rules are used here for now.)")
up = st.file_uploader("CSV file", type="csv")
if up is not None:
    try:
        u = pd.read_csv(up, parse_dates=["timestamp"])
        out = apply_rules(u)
        bad = out[out.rule_flag == 1]
        st.write(f"{len(bad)} of {len(out)} rows failed at least one check.")
        st.dataframe(bad)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
