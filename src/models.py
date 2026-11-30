"""
Unsupervised anomaly models.

Isolation Forest
    Randomly splits the feature space. Odd points get isolated in fewer
    splits, so they get a higher anomaly score.

Autoencoder
    A small neural net (sklearn MLP) that learns to squeeze the features
    down to 6 numbers and rebuild them. It only learns what "normal"
    looks like, so faulty readings come back with a big reconstruction
    error. We train it only on rows that passed the rule checks.

Neither model uses the labels. Labels are only used for evaluation.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler


class SpatialCheck:
    """Neighbour comparison. If a station's 24h median difference from
    the other stations goes beyond k robust standard deviations, flag it.
    Simple, but it's the only thing here that reliably catches slow drift."""

    SENSORS = ["temp_c", "rh_pct", "pressure_hpa"]

    def __init__(self, k=4.0):
        self.k = k
        self.sd = {}

    def fit(self, df):
        for c in self.SENSORS:
            s = df[f"{c}_nbr_res24"]
            self.sd[c] = (s - s.median()).abs().median() * 1.4826
        return self

    def score(self, df):
        z = [df[f"{c}_nbr_res24"].abs() / self.sd[c] for c in self.SENSORS]
        return np.max(np.vstack(z), axis=0)

    def predict(self, df):
        return (self.score(df) > self.k).astype(int)

    def sensors(self, df):
        """Which sensors are past the threshold, e.g. "temp_c" or ""."""
        hits = pd.DataFrame({
            c: df[f"{c}_nbr_res24"].abs() / self.sd[c] > self.k for c in self.SENSORS
        }, index=df.index)
        return hits.apply(lambda r: ";".join(c for c in self.SENSORS if r[c]), axis=1)


class IForestDetector:
    def __init__(self, contamination=0.08, seed=0):
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=300, contamination=contamination, random_state=seed, n_jobs=-1
        )

    def fit(self, X):
        self.model.fit(self.scaler.fit_transform(X))
        return self

    def score(self, X):
        # sklearn gives higher = more normal, flip it
        return -self.model.score_samples(self.scaler.transform(X))

    def predict(self, X):
        return (self.model.predict(self.scaler.transform(X)) == -1).astype(int)


class AutoencoderDetector:
    def __init__(self, hidden=(24, 6, 24), threshold_pct=97.0, seed=0):
        self.scaler = RobustScaler()
        self.threshold_pct = threshold_pct
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="tanh",
            max_iter=400,
            early_stopping=True,
            random_state=seed,
        )
        self.threshold = None

    def _prep(self, X, fit=False):
        Z = self.scaler.fit_transform(X) if fit else self.scaler.transform(X)
        # clip so one crazy value doesn't blow up training
        return np.clip(Z, -10, 10)

    def fit(self, X):
        Z = self._prep(X, fit=True)
        self.model.fit(Z, Z)
        err = self._error(Z)
        self.threshold = np.percentile(err, self.threshold_pct)
        return self

    def _error(self, Z):
        return np.mean((self.model.predict(Z) - Z) ** 2, axis=1)

    def score(self, X):
        return self._error(self._prep(X))

    def predict(self, X):
        return (self.score(X) > self.threshold).astype(int)
