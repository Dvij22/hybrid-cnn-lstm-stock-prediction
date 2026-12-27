"""Scaler and split checks that keep test-period features out of training."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FEATURE_COLS, WINDOW_SIZE
from src.preprocess import preprocess_data


def _sample_frame(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(1)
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


def _window_bars(target_idx: np.ndarray) -> set[int]:
    bars: set[int] = set()
    for target in target_idx:
        bars.update(range(int(target) - WINDOW_SIZE, int(target)))
    return bars


def test_scaler_fits_training_period_only():
    df = _sample_frame()
    split = preprocess_data(df)
    train_end = int(split.train_target_idx[-1])
    spiked = df.copy()
    spiked.loc[spiked.index[train_end + 1] :, "Log_Return"] = 9.0
    spiked.loc[spiked.index[train_end + 1] :, "RSI_14"] = 99.0

    leaked = preprocess_data(spiked)
    return_idx = FEATURE_COLS.index("Log_Return")
    rsi_idx = FEATURE_COLS.index("RSI_14")
    train_return_max = float(df["Log_Return"].iloc[: train_end + 1].max())
    train_rsi_max = float(df["RSI_14"].iloc[: train_end + 1].max())
    full_return_max = float(spiked["Log_Return"].max())

    assert full_return_max > train_return_max
    assert np.isclose(leaked.scaler.data_max_[return_idx], train_return_max)
    assert np.isclose(leaked.scaler.data_max_[rsi_idx], train_rsi_max)
    assert leaked.scaler.data_max_[return_idx] < full_return_max
    assert np.array_equal(split.scaler.data_max_, leaked.scaler.data_max_)
    assert np.array_equal(split.scaler.data_min_, leaked.scaler.data_min_)
    assert split.train_target_idx[-1] < split.val_target_idx[0] < split.test_target_idx[0]


def test_embargo_leaves_no_shared_window_bars():
    split = preprocess_data(_sample_frame())
    train_bars = _window_bars(split.train_target_idx)
    val_bars = _window_bars(split.val_target_idx)
    test_bars = _window_bars(split.test_target_idx)
    assert train_bars.isdisjoint(val_bars)
    assert val_bars.isdisjoint(test_bars)
    assert train_bars.isdisjoint(test_bars)


def test_windows_do_not_include_the_target_day_return():
    df = _sample_frame()
    split = preprocess_data(df)
    target_row = int(split.test_target_idx[0])
    window_returns = split.X_test[0, :, FEATURE_COLS.index("Log_Return")]
    raw_window = df["Log_Return"].iloc[target_row - WINDOW_SIZE : target_row].to_numpy()
    restored = split.scaler.inverse_transform(
        np.column_stack(
            [
                window_returns,
                np.zeros((WINDOW_SIZE, len(FEATURE_COLS) - 1)),
            ]
        )
    )[:, 0]
    assert target_row >= WINDOW_SIZE
    assert len(window_returns) == WINDOW_SIZE
    assert np.allclose(restored, raw_window)
    assert np.isclose(df["Log_Return"].iloc[target_row], split.y_test[0])
