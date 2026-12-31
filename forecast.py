"""Data splitting, scaling, baselines and metrics. No TensorFlow needed here."""
import numpy as np
import pandas as pd


def load_close(path):
    """Closing prices in date order."""
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    close = df["Close"].to_numpy(dtype=float)
    if np.isnan(close).any() or (close <= 0).any():
        raise ValueError("Close contains missing or non-positive prices")
    return df["Date"].to_numpy(), close


def split_points(n, train=0.65, val=0.15):
    """Chronological split: [0, a) train, [a, b) validation, [b, n) test."""
    return int(n * train), int(n * (train + val))


class Scaler:
    """Standardise using statistics from the training period only."""

    def fit(self, x):
        self.mean, self.std = float(np.mean(x)), float(np.std(x))
        return self

    def transform(self, x):
        return (np.asarray(x) - self.mean) / self.std

    def inverse(self, z):
        return np.asarray(z) * self.std + self.mean


def windows(series, targets, lookback):
    """For each target index t, return series[t-lookback:t] and series[t]."""
    targets = np.asarray(targets)
    if targets.min() < lookback:
        raise ValueError("not enough history before the first target")
    x = np.stack([series[t - lookback:t] for t in targets])
    return x[..., None], series[targets]


def rmse(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {predicted.shape}")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return float(np.mean(np.abs(actual - predicted) / actual) * 100)


def naive(close, targets, horizon):
    """Tomorrow (or day h) equals the last known price."""
    return close[np.asarray(targets) - horizon]


def drift(close, targets, horizon, train_end):
    """Last known price grown at the average training-period log return."""
    mean_return = np.mean(np.diff(np.log(close[:train_end])))
    return naive(close, targets, horizon) * np.exp(mean_return * horizon)
