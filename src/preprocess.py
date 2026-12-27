"""Turn a feature table into scaled sliding-window samples."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import FEATURE_COLS, SPLIT_EMBARGO, TARGET_COL, TRAIN_FRACTION, VAL_FRACTION, WINDOW_SIZE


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
    train_target_idx: np.ndarray
    val_target_idx: np.ndarray
    test_target_idx: np.ndarray
    close: np.ndarray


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


def make_windows(features: np.ndarray, target: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build windows that end the day before each target row."""
    windows, targets, target_rows = [], [], []
    for i in range(window_size, len(features)):
        windows.append(features[i - window_size : i])
        targets.append(target[i])
        target_rows.append(i)
    return np.array(windows), np.array(targets), np.array(target_rows)


def preprocess_data(
    df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    embargo: int = SPLIT_EMBARGO,
) -> PreparedSplit:
    """Fit the feature scaler on the training period, then build embargoed time splits."""
    feature_cols = list(FEATURE_COLS)
    missing = [col for col in feature_cols + [TARGET_COL, "Close"] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    require_history(df, window_size=window_size)
    features = df[feature_cols].copy()
    target = df[TARGET_COL].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)

    target_rows = np.arange(window_size, len(df))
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
    scaler.fit(features.iloc[: train_end_row + 1])
    scaled = scaler.transform(features)
    X, y, _ = make_windows(scaled, target, window_size)
    return PreparedSplit(
        X[train_slice],
        y[train_slice],
        X[val_slice],
        y[val_slice],
        X[test_slice],
        y[test_slice],
        scaler,
        feature_cols,
        train_target_idx,
        val_target_idx,
        test_target_idx,
        close,
    )
