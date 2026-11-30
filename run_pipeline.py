"""
Runs the whole thing end to end:
    generate data -> rule checks -> features -> train models -> evaluate

Split is by time: first 70% of days for training, last 30% for testing.
(Random split would leak, since neighbouring hours are almost the same.)

Outputs go to results/ and figures/.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from generate_data import generate
from rules import apply_rules
from features import build_features
from models import SpatialCheck, IForestDetector, AutoencoderDetector
from impute import estimate_replacements

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def metrics(y, pred, score=None):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}
    if score is not None:
        out["roc_auc"] = round(roc_auc_score(y, score), 3)
    return out


def recall_by_type(df, col):
    rows = df[df.is_anomaly == 1]
    return rows.groupby("anomaly_type")[col].mean().round(3).to_dict()


def main():
    print("1. generating data")
    raw = generate(days=120, seed=42, keep_truth=True)
    truth_cols = [c for c in raw.columns if c.startswith("true_")]
    # the saved dataset looks like a real station export: no truth columns
    raw.drop(columns=truth_cols).to_csv("data/aws_synthetic.csv", index=False)

    print("2. rule checks")
    df = apply_rules(raw)

    print("3. features")
    df, feats = build_features(df)

    cut = df["timestamp"].min() + 0.7 * (df["timestamp"].max() - df["timestamp"].min())
    train = df[df.timestamp < cut]
    test = df[df.timestamp >= cut].copy()
    print(f"   train rows {len(train)}, test rows {len(test)}, features {len(feats)}")

    print("4. spatial (neighbour) check")
    sp = SpatialCheck(k=4.0).fit(train[train.rule_flag == 0])
    test["spatial_score"] = sp.score(test)
    test["spatial_flag"] = sp.predict(test)
    test["spatial_sensors"] = sp.sensors(test)

    print("5. isolation forest")
    iso = IForestDetector(contamination=0.08).fit(train[feats])
    test["iso_score"] = iso.score(test[feats])
    test["iso_flag"] = iso.predict(test[feats])

    print("6. autoencoder")
    ae = AutoencoderDetector().fit(train.loc[train.rule_flag == 0, feats])
    test["ae_score"] = ae.score(test[feats])
    test["ae_flag"] = ae.predict(test[feats])

    # hybrid: rules catch the obvious stuff, spatial check catches drift,
    # isolation forest picks up noisy stretches
    test["hybrid_flag"] = (
        (test.rule_flag == 1) | (test.spatial_flag == 1) | (test.iso_flag == 1)
    ).astype(int)

    y = test["is_anomaly"]
    results = {
        "rules": metrics(y, test.rule_flag),
        "spatial_check": metrics(y, test.spatial_flag, test.spatial_score),
        "isolation_forest": metrics(y, test.iso_flag, test.iso_score),
        "autoencoder": metrics(y, test.ae_flag, test.ae_score),
        "hybrid": metrics(y, test.hybrid_flag),
    }
    by_type = {
        "rules": recall_by_type(test, "rule_flag"),
        "spatial_check": recall_by_type(test, "spatial_flag"),
        "isolation_forest": recall_by_type(test, "iso_flag"),
        "autoencoder": recall_by_type(test, "ae_flag"),
        "hybrid": recall_by_type(test, "hybrid_flag"),
    }

    print("7. which sensor + replacement values")
    # sensors named by the rules and the spatial check
    def join(a, b):
        parts = sorted(set(filter(None, f"{a};{b}".split(";"))))
        return ";".join(parts)
    test["fault_sensors"] = [join(a, b) for a, b in zip(test.rule_sensors, test.spatial_sensors)]

    # sensor identification: of the faults we caught, how often is the right sensor named?
    caught = test[(test.hybrid_flag == 1) & (test.is_anomaly == 1)]
    named = caught[caught.fault_sensors != ""]
    right = [t in f.split(";") for t, f in zip(named.anomaly_sensor, named.fault_sensors)]
    sensor_id = {
        "caught_faults": int(len(caught)),
        "sensor_named": int(len(named)),
        "right_sensor": round(float(np.mean(right)), 3) if len(right) else None,
    }

    test = estimate_replacements(test, "fault_sensors")
    # how close are the estimates to the true value, on faults we caught?
    repl = {}
    for col in ["temp_c", "rh_pct", "pressure_hpa", "wind_ms"]:
        hit = test[(test.hybrid_flag == 1) & (test.anomaly_sensor == col)]
        if len(hit):
            raw_err = (hit[col].where(hit[col] != -999) - hit[f"true_{col}"]).abs().mean()
            est_err = (hit[f"{col}_est"] - hit[f"true_{col}"]).abs().mean()
            repl[col] = {"n": int(len(hit)), "raw_mae": round(float(raw_err), 2),
                         "estimate_mae": round(float(est_err), 2)}

    summary = {
        "rows_total": int(len(df)),
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "anomaly_rate_test": round(float(y.mean()), 3),
        "overall": results,
        "recall_by_type": by_type,
        "sensor_identification": sensor_id,
        "replacement_error": repl,
    }
    with open("results/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    keep = ["timestamp", "station", "temp_c", "rh_pct", "pressure_hpa", "wind_ms", "rain_mm",
            "is_anomaly", "anomaly_type", "anomaly_sensor", "rule_flag", "rule_reason",
            "spatial_score", "spatial_flag", "spatial_sensors", "rule_sensors", "iso_score", "iso_flag", "ae_score", "ae_flag", "hybrid_flag",
            "fault_sensors", "temp_c_est", "rh_pct_est", "pressure_hpa_est", "wind_ms_est"]
    test[keep].to_csv("results/test_predictions.csv", index=False)

    print("\n=== overall (test set) ===")
    print(pd.DataFrame(results).T)
    print("\n=== recall by fault type ===")
    print(pd.DataFrame(by_type))
    print("\n=== replacement estimates (mean abs error vs true value) ===")
    print(pd.DataFrame(repl).T)
    print("\n=== sensor identification ===")
    print(sensor_id)

    make_figures(raw, test, results, by_type)
    print("\ndone, see results/ and figures/")


def make_figures(raw, test, results, by_type):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # fig 1: a week of temperature at all stations
    wk = raw[(raw.timestamp >= "2026-09-01") & (raw.timestamp < "2026-09-08")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for st, g in wk.groupby("station"):
        ax.plot(g.timestamp, g.temp_c.where(g.temp_c != -999), lw=1, label=st.split("_")[1])
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("One week of hourly temperature, all stations")
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("figures/01_week_temperature.png", dpi=150)
    plt.close(fig)

    # fig 2: fault type counts
    counts = raw[raw.is_anomaly == 1].anomaly_type.value_counts()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(counts.index, counts.values, color="#4C72B0")
    ax.set_ylabel("Faulty hourly readings")
    ax.set_title("Injected faults by type")
    fig.tight_layout()
    fig.savefig("figures/02_fault_counts.png", dpi=150)
    plt.close(fig)

    # fig 3: F1 comparison
    names = ["Rules", "Spatial\ncheck", "Isolation\nForest", "Autoencoder", "Hybrid"]
    keys = list(results)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(keys))
    w = 0.26
    for i, m in enumerate(["precision", "recall", "f1"]):
        ax.bar(x + (i - 1) * w, [results[k][m] for k in keys], w, label=m.capitalize())
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_title("Detection performance on test set (last 36 days)")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/03_model_comparison.png", dpi=150)
    plt.close(fig)

    # fig 4: recall by type heatmap
    bt = pd.DataFrame(by_type)
    bt.columns = ["Rules", "Spatial", "IForest", "Autoenc.", "Hybrid"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    im = ax.imshow(bt.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(bt.shape[1]))
    ax.set_xticklabels(bt.columns)
    ax.set_yticks(range(bt.shape[0]))
    ax.set_yticklabels(bt.index)
    for i in range(bt.shape[0]):
        for j in range(bt.shape[1]):
            v = bt.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.6 else "black", fontsize=9)
    ax.set_title("Recall by fault type")
    fig.tight_layout()
    fig.savefig("figures/04_recall_by_type.png", dpi=150)
    plt.close(fig)

    # fig 5: drift example. drift is hard to see in the raw signal, so we
    # plot the faulty station against the median of its neighbours
    import matplotlib.dates as mdates
    drift = test[test.anomaly_type == "drift"]
    if len(drift):
        # pick the drift event the spatial check caught best
        best = drift.groupby(["station", "anomaly_sensor"]).spatial_flag.mean().idxmax()
        st, sensor = best
        ev = drift[(drift.station == st) & (drift.anomaly_sensor == sensor)]
        t0 = ev.timestamp.min() - pd.Timedelta(days=3)
        t1 = ev.timestamp.max() + pd.Timedelta(days=2)
        win = raw[raw.timestamp.between(t0, t1)].copy()
        win[sensor] = win[sensor].mask(win[sensor] == -999)
        wide = win.pivot(index="timestamp", columns="station", values=sensor)
        others = wide.drop(columns=st).median(axis=1)
        diff = (wide[st] - others).rolling(24, min_periods=1).median()
        g = test[(test.station == st) & test.timestamp.between(t0, t1)].set_index("timestamp")

        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True,
                                     gridspec_kw={"height_ratios": [1.4, 1]})
        a1.plot(wide.index, wide[st], lw=1, color="#C44E52", label=st.split("_")[1])
        a1.plot(others.index, others, lw=1, color="#555", alpha=0.8, label="median of other stations")
        a1.set_ylabel(sensor)
        a1.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
        a1.set_title(f"Drift example: {sensor} at {st.split('_')[1]}")

        a2.plot(diff.index, diff, lw=1.2, color="#333")
        a2.axvspan(ev.timestamp.min(), ev.timestamp.max(), color="#f4c7c3", alpha=0.6, label="actual drift")
        hit = g[g.spatial_flag == 1]
        a2.scatter(hit.index, diff.reindex(hit.index), s=8, color="#C44E52", zorder=3, label="flagged")
        a2.set_ylabel("24h diff vs\nneighbours")
        a2.legend(frameon=False, fontsize=8, loc="lower left")
        a2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        fig.tight_layout()
        fig.savefig("figures/05_drift_example.png", dpi=150)
        plt.close(fig)

if __name__ == "__main__":
    main()
