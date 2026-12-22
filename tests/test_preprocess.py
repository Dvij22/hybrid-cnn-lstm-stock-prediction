"""Windowing checks that do not need market downloads or TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FEATURE_COLS, WINDOW_SIZE
from src.preprocess import invert_close, preprocess_data


def _sample_frame(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(0)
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


def test_preprocess_shapes_and_time_split():
    df = _sample_frame()
    X_train, y_train, X_test, y_test, scaler, feature_cols, target_idx = preprocess_data(df)

    n_samples = len(df) - WINDOW_SIZE
    assert feature_cols == FEATURE_COLS
    assert target_idx == FEATURE_COLS.index("Close")
    assert X_train.shape[1:] == (WINDOW_SIZE, len(FEATURE_COLS))
    assert len(X_train) + len(X_test) == n_samples
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert len(X_train) == int(n_samples * 0.8)

    restored = invert_close(y_test, scaler, feature_cols, target_idx)
    assert restored.shape == y_test.shape
    assert np.all(np.isfinite(restored))
