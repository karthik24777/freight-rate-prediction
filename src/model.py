"""Data cleaning, features and models for freight rate prediction."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

DATA = Path(__file__).resolve().parents[1] / "data"
START = pd.Timestamp("2025-01-01")
OUTLIER_LOG_GAP = 0.20   # about +/-22%; normal noise is about 4%
QUARTER_RAMP_DAYS = 21


def load(name):
    return pd.read_csv(DATA / f"{name}.csv", parse_dates=["date"])


def daily_market(*frames):
    """Median market_index per date. Uses features only, never rates."""
    return pd.concat(f[["date", "market_index"]] for f in frames).groupby("date").market_index.median()


def clean(df, market):
    df = df.copy()
    df["weight"] = df.weight.abs()                      # negative weights are sign errors
    df["weight_missing"] = df.weight.isna().astype(int)
    df["weight"] = df.weight.fillna(31_500)             # about the median load
    df["market_day"] = df.date.map(market)
    df["market_dev"] = (df.market_index - df.market_day).fillna(0.0)
    df["days"] = (df.date - START).dt.days
    quarter_end = df.date.dt.to_period("Q").dt.end_time.dt.normalize()
    left = (quarter_end - df.date).dt.days
    df["quarter_ramp"] = np.clip(1 - left / QUARTER_RAMP_DAYS, 0, None)
    return df


def log_rpm(df):
    return np.log(df.posted_rate / df.distance).to_numpy()


# Fixed grid of map anchor points, so a city never seen in training still gets
# a location effect from its coordinates.
_ANCHORS = np.array([(la, lo) for la in np.arange(26, 46, 4.0) for lo in np.arange(-122, -67, 5.0)])


def _spatial(lat, lon, width=4.0):
    d2 = (lat[:, None] - _ANCHORS[:, 0]) ** 2 + (lon[:, None] - _ANCHORS[:, 1]) ** 2
    return np.exp(-d2 / (2 * width**2))


def design_matrix(df):
    ld = np.log(df.distance.to_numpy())
    base = np.column_stack([
        ld - 6.8, (ld - 6.8) ** 2, (ld - 6.8) ** 3, 100 / df.distance,
        df.equipment == "Reefer", df.equipment == "Flatbed",
        df.weight / 10_000, df.weight_missing,
        df.market_day, df.market_dev,
        df.days / 365, df.quarter_ramp,
    ]).astype(float)
    return np.hstack([
        base,
        _spatial(df.pickup_lat.to_numpy(), df.pickup_lon.to_numpy()),
        _spatial(df.delivery_lat.to_numpy(), df.delivery_lon.to_numpy()),
    ])


class StructuredModel:
    """Ridge regression on log(rate per mile), refitted without corrupted labels."""

    def fit(self, df):
        X, y = design_matrix(df), log_rpm(df)
        keep = np.ones(len(df), bool)
        for _ in range(4):
            self.model = Ridge(alpha=0.03).fit(X[keep], y[keep])
            keep = np.abs(y - self.model.predict(X)) < OUTLIER_LOG_GAP
        self.kept_ = keep
        return self

    def predict(self, df):
        return np.exp(self.model.predict(design_matrix(df))) * df.distance.to_numpy()


class BoostedModel:
    """Gradient boosting benchmark."""

    COLS = ["distance", "weight", "weight_missing", "pickup_lat", "pickup_lon",
            "delivery_lat", "delivery_lon", "market_day", "market_dev", "days", "quarter_ramp"]

    def __init__(self, quote_signal=False):
        self.cols = self.COLS + (["quote_signal"] if quote_signal else [])

    def _X(self, df):
        X = df[self.cols].copy()
        X["reefer"] = (df.equipment == "Reefer").astype(int)
        X["flatbed"] = (df.equipment == "Flatbed").astype(int)
        return X

    def fit(self, df):
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=600,
            max_leaf_nodes=31, min_samples_leaf=40, random_state=0,
        ).fit(self._X(df), log_rpm(df))
        return self

    def predict(self, df):
        return np.exp(self.model.predict(self._X(df))) * df.distance.to_numpy()


class HybridModel(StructuredModel):
    """Final model: structured ridge, plus small boosted trees on its errors.

    The ridge part carries the time trend and new locations; the trees only add
    a modest correction for interactions the linear form misses.
    """

    def fit(self, df):
        super().fit(df)
        kept = df[self.kept_]
        self.features = BoostedModel()
        ratio = np.log(kept.posted_rate / super().predict(kept))
        self.trees = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.02, max_iter=200,
            max_leaf_nodes=15, min_samples_leaf=200, random_state=0,
        ).fit(self.features._X(kept).drop(columns="days"), ratio)
        return self

    def predict(self, df):
        correction = self.trees.predict(self.features._X(df).drop(columns="days"))
        return super().predict(df) * np.exp(correction)


class Baseline:
    """Median rate per mile by equipment type."""

    def fit(self, df):
        self.rpm = (df.posted_rate / df.distance).groupby(df.equipment).median()
        return self

    def predict(self, df):
        return (df.equipment.map(self.rpm) * df.distance).to_numpy()
