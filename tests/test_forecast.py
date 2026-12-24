"""Forecast helpers that do not need market downloads or TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import engineer_features
from src.sentiment import append_forecast_bar, next_trading_days


def _ohlcv(n: int = 80) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-02", periods=n)
    close = pd.Series(range(100, 100 + n), index=index, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.5,
            "Low": close - 1.5,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=index,
    )


def test_next_trading_days_skips_weekend():
    days = next_trading_days("2024-01-05", 3)  # Friday
    assert [day.strftime("%Y-%m-%d") for day in days] == ["2024-01-08", "2024-01-09", "2024-01-10"]


def test_append_forecast_bar_keeps_features_usable():
    ohlcv = _ohlcv()
    future = next_trading_days(ohlcv.index[-1], 1)[0]
    updated = append_forecast_bar(ohlcv, future, close=181.25)
    features = engineer_features(updated)

    assert updated.index[-1] == future
    assert float(updated["Close"].iloc[-1]) == 181.25
    assert len(features) >= 30
    assert features.index[-1] == future
