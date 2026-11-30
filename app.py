"""
Streamlit dashboard for the AWS anomaly detection project.

Run:
    python run_pipeline.py      (only first time, makes results/)
    streamlit run app.py

Three tabs:
    Results       - explore the test period, compare methods
    Live replay   - step through the test period hour by hour, like a live feed
    Check a file  - upload your own station CSV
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
from features import build_features
from models import SpatialCheck
from impute import estimate_replacements
from io_utils import standardise_columns

st.set_page_config(page_title="AWS Anomaly Detection", layout="wide")

SENSOR_NAMES = {
    "temp_c": "Temperature (°C)",
    "rh_pct": "Relative humidity (%)",
    "pressure_hpa": "Pressure (hPa)",
    "wind_ms": "Wind speed (m/s)",
    "rain_mm": "Rainfall (mm)",
}
SHORT = {"temp_c": "Temperature", "rh_pct": "Humidity", "pressure_hpa": "Pressure",
         "wind_ms": "Wind", "rain_mm": "Rain"}
RULE_TEXT = {"missing": "missing / invalid value", "range": "outside physical limits",
             "step": "sudden jump and back", "stuck": "same value repeated (stuck sensor)"}
METHODS = {
    "Hybrid (final)": "hybrid_flag",
    "Rule checks": "rule_flag",
    "Spatial check": "spatial_flag",
    "Isolation Forest": "iso_flag",
    "Autoencoder": "ae_flag",
}


def explain(row):
    """Plain-language reason for a flag."""
    reasons = []
    rr = row.get("rule_reason", "")
    if isinstance(rr, str) and rr:
        sensor, kind = rr.rsplit("_", 1)
        reasons.append(f"{SHORT.get(sensor, sensor)}: {RULE_TEXT.get(kind, kind)}")
    if row.get("spatial_flag", 0) == 1:
        drifting = [SHORT.get(c, c) for c in str(row.get("spatial_sensors", "")).split(";") if c]
        who = " / ".join(drifting) + ": " if drifting else ""
        reasons.append(f"{who}drifting away from neighbouring stations")
    if row.get("iso_flag", 0) == 1:
        reasons.append("unusual pattern (Isolation Forest)")
    return "; ".join(reasons) if reasons else ""


def plot_series(d, sensor, flag_col, label, show_truth=True, show_est=True):
    y = d[sensor].mask(d[sensor] == -999)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(d.timestamp, y, lw=0.9, color="#333", label=SENSOR_NAMES[sensor])
    if show_truth and "anomaly_sensor" in d:
        truth = d[(d.is_anomaly == 1) & (d.anomaly_sensor == sensor)]
        ax.scatter(truth.timestamp, truth[sensor].mask(truth[sensor] == -999),
                   s=40, facecolors="none", edgecolors="#E69F00", lw=1.2, label="actual fault")
    flagged = d[d[flag_col] == 1]
    ax.scatter(flagged.timestamp, flagged[sensor].mask(flagged[sensor] == -999),
               s=10, color="#C44E52", label=f"flagged ({label})", zorder=3)
    est_col = f"{sensor}_est"
    if show_est and est_col in d and len(flagged):
        ax.scatter(flagged.timestamp, flagged[est_col], s=10, marker="x",
                   color="#4C72B0", label="estimated value", zorder=3)
    ax.set_ylabel(SENSOR_NAMES[sensor])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    return fig


@st.cache_data
def load_results():
    if not os.path.exists("results/test_predictions.csv"):
        subprocess.run([sys.executable, "run_pipeline.py"], check=True)
    df = pd.read_csv("results/test_predictions.csv", parse_dates=["timestamp"])
    df["reason"] = df.apply(explain, axis=1)
    with open("results/metrics.json") as f:
        metrics = json.load(f)
    return df, metrics


df, metrics = load_results()
stations = sorted(df.station.unique())
nice = lambda s: s.split("_", 1)[1] if "_" in s else s

st.title("Anomaly Detection for Automatic Weather Stations")
st.caption("Synthetic hourly data from 6 stations in Punjab. Test period = last 30% of days.")

tab_results, tab_live, tab_file = st.tabs(["Results", "Live replay", "Check a file"])

# =====================================================================
with tab_results:
    c1, c2, c3 = st.columns(3)
    station = c1.selectbox("Station", stations, format_func=nice, key="r_station")
    sensor = c2.selectbox("Sensor", list(SENSOR_NAMES), format_func=SENSOR_NAMES.get, key="r_sensor")
    method = c3.selectbox("Detection method", list(METHODS), key="r_method")
    show_truth = st.checkbox("Show actual faults (ground truth)", value=True)

    flag_col = METHODS[method]
    d = df[df.station == station]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Readings", f"{len(d):,}")
    m2.metric("Flagged", int(d[flag_col].sum()))
    m3.metric("Actual faults", int(d.is_anomaly.sum()))
    caught = int(((d.is_anomaly == 1) & (d[flag_col] == 1)).sum())
    m4.metric("Faults caught", f"{caught} / {int(d.is_anomaly.sum())}")

    st.pyplot(plot_series(d, sensor, flag_col, method, show_truth,
                          show_est=(flag_col == "hybrid_flag")))
    st.caption("A flag marks the reading time at a station. If you see a flag on a "
               "normal-looking line, switch sensors: another sensor may be the cause. "
               "Blue crosses are estimated replacement values (hybrid only).")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Flagged readings")
        flagged = d[d[flag_col] == 1]
        cols = ["timestamp", "temp_c", "temp_c_est", "rh_pct", "rh_pct_est",
                "pressure_hpa", "pressure_hpa_est", "wind_ms", "fault_sensors", "reason", "anomaly_type"]
        st.dataframe(flagged[cols].rename(columns={"anomaly_type": "actual"}), height=320)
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
        if "replacement_error" in metrics:
            st.subheader("Replacement estimates")
            e = pd.DataFrame(metrics["replacement_error"]).T
            e.index = [SHORT[i] for i in e.index]
            e.columns = ["Faults", "Error before", "Error after"]
            st.dataframe(e)
            st.caption("Mean absolute error against the true value, for faults the hybrid caught. "
                       "Rows flagged only by Isolation Forest name no sensor, so they get no estimate.")
        if "sensor_identification" in metrics:
            si = metrics["sensor_identification"]
            st.caption(f"Faulty sensor named for {si['sensor_named']} of {si['caught_faults']} caught "
                       f"faults; right sensor {si['right_sensor']:.1%} of the time.")

# =====================================================================
with tab_live:
    st.write("Steps through the test period one hour at a time, as if readings were arriving "
             "live. Flags come from the hybrid detector.")

    times = sorted(df.timestamp.unique())
    if "live_i" not in st.session_state:
        st.session_state.live_i = 47          # start with two days of history on screen

    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    lstation = c1.selectbox("Station", stations, format_func=nice, key="l_station")
    if c2.button("Next hour"):
        st.session_state.live_i = min(st.session_state.live_i + 1, len(times) - 1)
    if c3.button("Next 6 hours"):
        st.session_state.live_i = min(st.session_state.live_i + 6, len(times) - 1)
    if c4.button("Next day"):
        st.session_state.live_i = min(st.session_state.live_i + 24, len(times) - 1)
    if c5.button("Reset"):
        st.session_state.live_i = 47

    now = times[st.session_state.live_i]
    seen = df[(df.station == lstation) & (df.timestamp <= now)]
    cur = seen.iloc[-1]
    last24 = seen.tail(24)
    health = 100 * (1 - last24.hybrid_flag.mean())

    st.markdown(f"**{pd.Timestamp(now):%d %b %Y, %H:%M}** · {nice(lstation)}")
    k1, k2, k3, k4, k5 = st.columns(5)
    for box, col in zip([k1, k2, k3, k4], ["temp_c", "rh_pct", "pressure_hpa", "wind_ms"]):
        val = cur[col]
        box.metric(SHORT[col], "missing" if val == -999 else f"{val:.1f}")
    k5.metric("Health (last 24 h)", f"{health:.0f}%")

    if cur.hybrid_flag == 1:
        est = ", ".join(f"{SHORT[c]} ≈ {cur[c + '_est']:.1f}"
                        for c in ["temp_c", "rh_pct", "pressure_hpa", "wind_ms"]
                        if abs(cur[c + "_est"] - cur[c]) > 1e-6)
        st.error(f"Flagged: {cur.reason or 'anomaly'}" + (f"  \nEstimated: {est}" if est else ""))
    else:
        st.success("Reading looks normal.")

    lsensor = st.selectbox("Chart sensor", ["temp_c", "rh_pct", "pressure_hpa", "wind_ms"],
                           format_func=SENSOR_NAMES.get, key="l_sensor")
    st.pyplot(plot_series(seen.tail(72), lsensor, "hybrid_flag", "hybrid", show_truth=False))

    st.subheader("Alert log")
    log = df[(df.timestamp <= now) & (df.hybrid_flag == 1)].sort_values("timestamp", ascending=False)
    log = log.assign(station=log.station.map(nice))[["timestamp", "station", "reason"]]
    st.dataframe(log.head(200), height=260)

# =====================================================================
with tab_file:
    st.write("Upload a station CSV. Column names are matched automatically "
             "(for example `temp`, `Temperature (C)`, `rh`, `pres`, `station_id`). "
             "Needs at least timestamp, temperature, humidity and pressure.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            original = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        u, mapping, missing = standardise_columns(original)
        if mapping:
            st.caption("Matched columns: " + ", ".join(f"`{k}` → {v}" for k, v in mapping.items()))
        if missing:
            st.error("Could not find these columns: " + ", ".join(missing))
            st.stop()

        bad_time = u.timestamp.isna().sum()
        if bad_time:
            st.warning(f"{bad_time} rows have an unreadable timestamp and were skipped.")
        u = u[u.timestamp.notna()].copy()
        dup = u.duplicated(["station", "timestamp"])
        if dup.any():
            st.warning(f"{int(dup.sum())} duplicate station/time rows were skipped.")
            u = u[~dup]
        u["_row"] = u.index          # remember original order for the export

        out = apply_rules(u)
        out["spatial_flag"] = 0
        out["spatial_sensors"] = ""
        out["iso_flag"] = 0

        # spatial check only makes sense with several stations and some history
        n_st = out.station.nunique()
        hours = out.groupby("station").size().min()
        if n_st >= 3 and hours >= 72:
            feats_df, _ = build_features(out.drop(columns=["spatial_flag", "iso_flag"]))
            sp = SpatialCheck().fit(feats_df[feats_df.rule_flag == 0])
            feats_df["spatial_flag"] = sp.predict(feats_df)
            feats_df["spatial_sensors"] = sp.sensors(feats_df)
            out = out.drop(columns=["spatial_flag", "spatial_sensors"]).merge(
                feats_df[["timestamp", "station", "spatial_flag", "spatial_sensors"]],
                on=["timestamp", "station"], how="left")
            out["spatial_flag"] = out.spatial_flag.fillna(0).astype(int)
            out["spatial_sensors"] = out.spatial_sensors.fillna("")
            st.caption(f"{n_st} stations found, so the neighbour (drift) check was used too.")
        else:
            st.caption("Rule checks only. The drift check needs 3+ stations with 72+ hours each.")

        out["flag"] = ((out.rule_flag == 1) | (out.spatial_flag == 1)).astype(int)
        out["fault_sensors"] = [
            ";".join(sorted(set(filter(None, f"{a};{b}".split(";")))))
            for a, b in zip(out.rule_sensors, out.spatial_sensors)
        ]
        out = estimate_replacements(out, "fault_sensors", max_gap_hours=6 if n_st >= 3 else 12)
        out["reason"] = out.apply(explain, axis=1)
        out = out.sort_values("_row")

        a, b, c = st.columns(3)
        a.metric("Rows checked", f"{len(out):,}")
        b.metric("Flagged", int(out.flag.sum()))
        c.metric("Stations", n_st)

        show = ["timestamp", "station", "temp_c", "temp_c_est", "rh_pct", "rh_pct_est",
                "pressure_hpa", "pressure_hpa_est", "fault_sensors", "reason"]
        st.dataframe(out[out.flag == 1][show], height=320)

        export = original.loc[out._row].reset_index(drop=True).add_prefix("input_")
        res = out[["flag", "fault_sensors", "reason", "temp_c_est", "rh_pct_est", "pressure_hpa_est",
                   "wind_ms_est"]].reset_index(drop=True)
        st.download_button("Download all rows with flags (CSV)",
                           pd.concat([export, res], axis=1).to_csv(index=False),
                           file_name="checked_station_data.csv")
