"""Windowing checks that do not need market downloads or TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FEATURE_COLS, SPLIT_EMBARGO, TARGET_COL, TRAIN_FRACTION, VAL_FRACTION, WINDOW_SIZE
from src.features import reconstruct_closes
from src.preprocess import min_history_rows, preprocess_data, split_sample_bounds


def _sample_frame(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    log_return = np.zeros(n)
    log_return[1:] = np.log(close[1:] / close[:-1])
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": rng.integers(1_000_000, 2_000_000, n),
            "Log_Return": log_return,
            "RSI_14": rng.uniform(20, 80, n),
            "ATR_14": rng.uniform(0.5, 2.0, n),
            "Lag_Return_1": np.roll(log_return, 1),
            "Lag_Return_2": np.roll(log_return, 2),
            "Lag_Return_3": np.roll(log_return, 3),
            "Realized_Vol_10": np.abs(rng.normal(0.01, 0.002, n)),
            "Volume_Z_20": rng.normal(0, 1, n),
        }
    )


def _window_bars(target_idx: np.ndarray, window_size: int) -> set[int]:
    bars: set[int] = set()
    for target in target_idx:
        bars.update(range(int(target) - window_size, int(target)))
    return bars


def test_preprocess_shapes_and_time_split():
    df = _sample_frame()
    split = preprocess_data(df)

    n_samples = len(df) - WINDOW_SIZE
    train_slice, val_slice, test_slice = split_sample_bounds(n_samples)
    n_train = int(n_samples * TRAIN_FRACTION)
    n_val = int(n_samples * VAL_FRACTION)
    assert split.feature_cols == FEATURE_COLS
    assert TARGET_COL == "Log_Return"
    assert "Close" not in split.feature_cols
    assert split.X_train.shape[1:] == (WINDOW_SIZE, len(FEATURE_COLS))
    assert len(split.X_train) == train_slice.stop - train_slice.start
    assert len(split.X_val) == val_slice.stop - val_slice.start
    assert len(split.X_test) == test_slice.stop - test_slice.start
    assert len(split.y_train) == len(split.X_train)
    assert len(split.y_val) == len(split.X_val)
    assert len(split.y_test) == len(split.X_test)
    assert len(split.X_train) == n_train
    assert val_slice.start == n_train + SPLIT_EMBARGO
    assert val_slice.stop == n_train + n_val
    assert test_slice.start == n_train + n_val + SPLIT_EMBARGO
    assert min(len(split.X_train), len(split.X_val), len(split.X_test)) >= 1
    assert np.allclose(split.y_test, df[TARGET_COL].to_numpy()[split.test_target_idx])

    restored = reconstruct_closes(split.close[split.test_target_idx - 1], split.y_test)
    assert restored.shape == split.y_test.shape
    assert np.allclose(restored, split.close[split.test_target_idx])


def test_split_windows_do_not_share_bars_across_cuts():
    split = preprocess_data(_sample_frame())
    train_bars = _window_bars(split.train_target_idx, WINDOW_SIZE)
    val_bars = _window_bars(split.val_target_idx, WINDOW_SIZE)
    test_bars = _window_bars(split.test_target_idx, WINDOW_SIZE)
    assert train_bars.isdisjoint(val_bars)
    assert val_bars.isdisjoint(test_bars)
    assert train_bars.isdisjoint(test_bars)


def test_short_history_is_rejected_and_minimum_split_keeps_one_sample():
    too_short = _sample_frame(min_history_rows() - 1)
    with pytest.raises(ValueError, match="Not enough price history"):
        preprocess_data(too_short)

    split = preprocess_data(_sample_frame(min_history_rows()))
    assert min(len(split.X_train), len(split.X_val), len(split.X_test)) >= 1
