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
│   ├── models.py          spatial check, Isolation Forest, autoencoder
│   ├── impute.py          estimated replacement values for faulty sensors
│   └── io_utils.py        matches column names in uploaded files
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

## Which sensor, and what it should have read

The rule checks and the spatial check also say **which sensor** failed. On the test set they
name a sensor for 367 of the 423 faults the hybrid catches, and it's the right sensor 99.7% of
the time. Rows flagged only by Isolation Forest don't name a sensor yet.

For a named faulty sensor, an **estimated replacement value** is given. Short gaps are filled
from the station's own nearby readings. Longer faults like drift use how the neighbouring
stations moved. Other sensors at the same station keep their readings, and the original value is
always kept next to the estimate.

Mean absolute error against the true value, on caught faults:

| Sensor | Faulty reading | Estimate |
|---|---|---|
| Temperature (°C) | 3.71 | 1.48 |
| Humidity (%) | 8.97 | 3.34 |
| Pressure (hPa) | 2.83 | 0.34 |
| Wind (m/s) | 3.40 | 2.97 |

Wind improves least because most wind faults are noise, caught only by Isolation Forest, which
doesn't name a sensor.

## Dashboard

Three tabs:

- **Results**: pick a station, sensor and method, then see flags against the real faults,
  estimated values, and the comparison tables.
- **Live replay**: step through the test period hour by hour (next hour, next 6 hours, next day)
  as if readings were arriving live. It shows the current reading, any alert with its reason
  and estimate, a station health score (share of clean readings in the last 24 hours) and an
  alert log.
- **Check a file**: upload your own CSV. Column names like `temp`, `Temperature (C)`, `rh`,
  `pres` or `station_id` are matched automatically. Rows with text or blank values are kept and
  flagged rather than dropped. With 3+ stations and 72+ hours each, the drift check runs too.
  You can download every row with its flag, faulty sensor, reason and estimates, alongside your
  original columns.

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
- [x] Streamlit dashboard (results, live replay, file upload)
- [x] Faulty sensor named for rule and spatial flags
- [x] Estimated replacement values for faulty sensors

Remaining (second half):
- [ ] Get real AWS data (IMD / state network) and test on it
- [ ] LSTM autoencoder on 24h windows (the row-level autoencoder is weak)
- [ ] Fix the spatial check's ~1 day lag after a fault clears
- [ ] Name the faulty sensor for Isolation Forest flags too
- [ ] Tune thresholds per station, handle new stations with little history
- [ ] Final report and demo
