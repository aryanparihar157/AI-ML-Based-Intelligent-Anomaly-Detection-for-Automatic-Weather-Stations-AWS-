# AI/ML Based Intelligent Anomaly Detection for Automatic Weather Stations (AWS)

Automatic Weather Stations send readings every hour (or faster) with nobody checking them on site.
Sensors fail in quiet ways: they get stuck, drift out of calibration, go noisy or just stop sending.
Bad readings then end up in forecasts and climate records.

This project tries to catch those bad readings automatically, using a mix of standard
quality-control rules and machine learning.

**Status: mid-term (about 50% done).** See [Progress](#progress) at the bottom.

## What's in here

```
├── src/
│   ├── generate_data.py   synthetic station data + planted faults
│   ├── rules.py           rule based QC (range, missing, step, stuck)
│   ├── features.py        feature engineering, neighbour comparison
│   └── models.py          spatial check, Isolation Forest, autoencoder
├── notebooks/
│   ├── 01_eda.ipynb       looking at the data and the fault types
│   └── 02_detection.ipynb building and comparing the methods
├── run_pipeline.py        runs everything, saves results + figures
├── app.py                 Streamlit dashboard
├── results/               metrics.json, test predictions, seed check
└── figures/               plots used in the report
```

## Data

There's no real AWS data available to us yet, so `generate_data.py` creates hourly readings
for 6 stations in Punjab (Aug to Nov 2026, 120 days, 17,280 rows). Stations share regional
weather and each has its own noise, altitude offset and daily cycle.

Sensors: temperature, relative humidity, pressure, wind speed, rainfall.

Faults planted (about 13% of rows):

| Type    | What happens                              | Typical cause              |
|---------|-------------------------------------------|----------------------------|
| spike   | one reading way off                       | electrical interference    |
| stuck   | same value repeated for 6 to 20 hours     | frozen sensor / logger bug |
| drift   | value slowly moves away over 3 to 7 days  | calibration drift, dirt    |
| dropout | -999 sent instead of a value              | power / comms failure      |
| noise   | readings jump around for 8 to 24 hours    | loose wiring               |

Since we plant the faults ourselves we know where they are, so we can score each method.

## Methods

1. **Rule checks**: physical range limits, missing values, hour-to-hour step limit
   (needs a jump up *and* back down, so a real weather change isn't flagged), and a check for
   5+ identical values in a row.
2. **Spatial check**: compares each station with the median of the other stations, after
   removing that station's normal offset for each hour of the day. If the 24h median of that
   difference goes past 4 robust standard deviations, it's flagged. This is what catches drift.
3. **Isolation Forest** on 27 features (hourly jumps, 6h rolling std, neighbour differences,
   hour of day, missing flags).
4. **Autoencoder**: an sklearn MLP (24-6-24) trained only on rows that passed the rules.
   High reconstruction error means anomaly.
5. **Hybrid**: rules OR spatial check OR Isolation Forest.

Train/test split is by time (first 84 days / last 36 days). A random split would leak, because
neighbouring hours are nearly identical.

## Results (test set, seed 42)

| Method           | Precision | Recall | F1    |
|------------------|-----------|--------|-------|
| Rules            | 0.993     | 0.205  | 0.340 |
| Spatial check    | 0.748     | 0.354  | 0.481 |
| Isolation Forest | 0.523     | 0.339  | 0.411 |
| Autoencoder      | 0.307     | 0.083  | 0.130 |
| **Hybrid**       | 0.615     | 0.637  | **0.626** |

Recall by fault type for the hybrid: dropout 1.00, stuck 1.00, spike 0.88, drift 0.57, noise 0.49.

Over 5 different random seeds the hybrid F1 ranges from 0.58 to 0.74 (mean 0.66), and it beats
every single method each time. See `results/seed_check.csv`.

Each method is good at different things. Rules handle dropouts and stuck sensors, the spatial
check handles drift, and Isolation Forest picks up noisy stretches. That's why the combination
works much better than any single method.

## Running it

```
pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

`run_pipeline.py` takes under 10 seconds on a laptop.

## Progress

Done (first half):
- [x] Problem study, fault types listed
- [x] Synthetic data generator with labelled faults
- [x] Rule based QC
- [x] Feature engineering + neighbour comparison
- [x] Spatial check, Isolation Forest, autoencoder baseline
- [x] Evaluation with time-based split, per fault type, multiple seeds
- [x] Streamlit dashboard

Remaining (second half):
- [ ] Get real AWS data (IMD / state network) and test on it
- [ ] LSTM autoencoder on 24h windows (the row-level autoencoder is weak)
- [ ] Fix the spatial check's ~1 day lag after a fault clears
- [ ] Tell the operator *which* sensor is faulty, not just which row
- [ ] Tune thresholds per station, handle new stations with little history
- [ ] Final report and demo
