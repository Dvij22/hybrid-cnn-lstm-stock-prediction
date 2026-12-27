"""Turn a price table into scaled sliding-window samples."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import FEATURE_COLS, SPLIT_EMBARGO, TRAIN_FRACTION, VAL_FRACTION, WINDOW_SIZE


class PreparedSplit(NamedTuple):
    """Chronological train/val/test windows plus the scaler fit on train only."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    feature_cols: list[str]
    target_idx: int
    train_target_idx: np.ndarray
    val_target_idx: np.ndarray
    test_target_idx: np.ndarray


def invert_close(values, scaler: MinMaxScaler, feature_cols: list[str], target_idx: int) -> np.ndarray:
    """Convert scaled close predictions back to dollar prices."""
    arr = np.asarray(values).reshape(-1)
    dummy = np.zeros((len(arr), len(feature_cols)))
    dummy[:, target_idx] = arr
    return scaler.inverse_transform(dummy)[:, target_idx]


def split_sample_bounds(
    n_samples: int,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    embargo: int = SPLIT_EMBARGO,
) -> tuple[slice, slice, slice]:
    """Reserve chronological 70/15/15 splits, then embargo both cuts."""
    if n_samples < 3:
        raise ValueError("Need at least three window samples to split train, val, and test.")
    n_train = int(n_samples * train_fraction)
    n_val = int(n_samples * val_fraction)
    n_test = n_samples - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("Need at least one reserved sample in train, val, and test.")

    val_start = n_train + embargo
    val_end = n_train + n_val
    test_start = n_train + n_val + embargo
    if (val_end - val_start) < 1 or (n_samples - test_start) < 1:
        raise ValueError(
            f"Not enough samples ({n_samples}) for a 70/15/15 split after embargo {embargo} at both cuts."
        )
    return slice(0, n_train), slice(val_start, val_end), slice(test_start, n_samples)


def min_window_samples(
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    embargo: int = SPLIT_EMBARGO,
) -> int:
    """Return the smallest window-sample count that can satisfy the embargoed split."""
    for n_samples in range(3, 10_000):
        try:
            split_sample_bounds(
                n_samples,
                train_fraction=train_fraction,
                val_fraction=val_fraction,
                embargo=embargo,
            )
            return n_samples
        except ValueError:
            continue
    raise RuntimeError("Could not find a feasible embargoed train/val/test split.")


def min_history_rows(window_size: int = WINDOW_SIZE) -> int:
    """Return the minimum engineered rows needed for windows plus the embargoed split."""
    return window_size + min_window_samples()


def require_history(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> None:
    """Raise a clear error when history is too short for the embargoed split."""
    needed = min_history_rows(window_size)
    if len(df) < needed:
        raise ValueError(
            f"Not enough price history ({len(df)} rows) for an embargoed train/val/test split; "
            f"need at least {needed} rows. Use period 2y or longer."
        )


def preprocess_data(
    df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    embargo: int = SPLIT_EMBARGO,
) -> PreparedSplit:
    """Fit the scaler on the training period, then build embargoed time splits."""
    feature_cols = list(FEATURE_COLS)
    data = df[feature_cols].copy()
    require_history(data, window_size=window_size)

    target_rows = np.arange(window_size, len(data))
    train_slice, val_slice, test_slice = split_sample_bounds(
        len(target_rows),
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        embargo=embargo,
    )
    train_target_idx = target_rows[train_slice]
    val_target_idx = target_rows[val_slice]
    test_target_idx = target_rows[test_slice]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_end_row = int(train_target_idx[-1])
    scaler.fit(data.iloc[: train_end_row + 1])
    scaled_data = scaler.transform(data)

    target_idx = feature_cols.index("Close")
    windows, targets = [], []
    for i in range(window_size, len(scaled_data)):
        windows.append(scaled_data[i - window_size : i])
        targets.append(scaled_data[i, target_idx])

    X = np.array(windows)
    y = np.array(targets)
    return PreparedSplit(
        X[train_slice],
        y[train_slice],
        X[val_slice],
        y[val_slice],
        X[test_slice],
        y[test_slice],
        scaler,
        feature_cols,
        target_idx,
        train_target_idx,
        val_target_idx,
        test_target_idx,
    )
