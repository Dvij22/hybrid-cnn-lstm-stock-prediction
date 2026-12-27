"""Scaler and split checks that keep test-period prices out of training."""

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
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": rng.integers(1_000_000, 2_000_000, n),
            "Log_Return": rng.normal(0, 0.01, n),
            "RSI_14": rng.uniform(20, 80, n),
            "ATR_14": rng.uniform(0.5, 2.0, n),
            "Lag_Return_1": rng.normal(0, 0.01, n),
            "Lag_Return_2": rng.normal(0, 0.01, n),
            "Lag_Return_3": rng.normal(0, 0.01, n),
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
    spiked.loc[spiked.index[train_end + 1] :, "Close"] = 10_000.0
    spiked.loc[spiked.index[train_end + 1] :, "High"] = 10_001.0

    leaked = preprocess_data(spiked)
    close_idx = FEATURE_COLS.index("Close")
    high_idx = FEATURE_COLS.index("High")
    train_close_max = float(df["Close"].iloc[: train_end + 1].max())
    train_high_max = float(df["High"].iloc[: train_end + 1].max())
    full_close_max = float(spiked["Close"].max())

    assert full_close_max > train_close_max
    assert np.isclose(leaked.scaler.data_max_[close_idx], train_close_max)
    assert np.isclose(leaked.scaler.data_max_[high_idx], train_high_max)
    assert leaked.scaler.data_max_[close_idx] < full_close_max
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
