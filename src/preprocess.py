"""Turn a price table into scaled sliding-window samples."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import FEATURE_COLS, TRAIN_FRACTION, WINDOW_SIZE


def invert_close(values, scaler: MinMaxScaler, feature_cols: list[str], target_idx: int) -> np.ndarray:
    """Convert scaled close predictions back to dollar prices."""
    arr = np.asarray(values).reshape(-1)
    dummy = np.zeros((len(arr), len(feature_cols)))
    dummy[:, target_idx] = arr
    return scaler.inverse_transform(dummy)[:, target_idx]


def preprocess_data(
    df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    train_fraction: float = TRAIN_FRACTION,
):
    """Scale features, build 30-day windows, and split by time."""
    feature_cols = list(FEATURE_COLS)
    data = df[feature_cols].copy()

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    target_idx = feature_cols.index("Close")
    windows, targets = [], []
    for i in range(window_size, len(scaled_data)):
        windows.append(scaled_data[i - window_size : i])
        targets.append(scaled_data[i, target_idx])

    X = np.array(windows)
    y = np.array(targets)
    split = int(len(X) * train_fraction)
    return X[:split], y[:split], X[split:], y[split:], scaler, feature_cols, target_idx
