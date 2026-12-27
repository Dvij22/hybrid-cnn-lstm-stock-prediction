"""Forecast helpers that do not need market downloads or TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calendar import next_trading_days
from src.data import engineer_features
from src.features import append_close_bar, currency_symbol
from src.uncertainty import conformal_quantile, widen_residual_band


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


def test_next_trading_days_skips_us_independence_day():
    days = next_trading_days("2024-07-03", 1, ticker="AAPL")
    assert days[0].strftime("%Y-%m-%d") == "2024-07-05"


def test_next_trading_days_skips_observed_new_years_day_on_prior_december():
    days = next_trading_days("2021-12-30", 1, ticker="AAPL")
    assert days[0].strftime("%Y-%m-%d") == "2022-01-03"


def test_next_trading_days_skips_india_republic_day():
    days = next_trading_days("2024-01-25", 1, ticker="RELIANCE.NS")
    assert days[0].strftime("%Y-%m-%d") == "2024-01-29"


def test_append_close_bar_keeps_return_features_usable():
    ohlcv = _ohlcv()
    future = next_trading_days(ohlcv.index[-1], 1)[0]
    updated = append_close_bar(ohlcv, future, close=181.25)
    features = engineer_features(updated)

    assert updated.index[-1] == future
    assert float(updated["Close"].iloc[-1]) == 181.25
    assert len(features) >= 30
    assert features.index[-1] == future
    assert "Close" not in {"Log_Return", "RSI_14", "Volume_Z_20"}


def test_constant_volume_does_not_drop_the_feature_table():
    features = engineer_features(_ohlcv())
    assert len(features) >= 30
    assert np.allclose(features["Volume_Z_20"], 0.0)


def test_currency_symbol_is_rupee_for_india_tickers():
    assert currency_symbol("RELIANCE.NS") == "₹"
    assert currency_symbol("AAPL") == "$"


def test_conformal_bands_widen_with_horizon():
    residuals = np.array([0.01, -0.02, 0.015, -0.005, 0.03])
    width = conformal_quantile(residuals, alpha=0.1)
    assert widen_residual_band(width, 1) == width
    assert widen_residual_band(width, 4) > widen_residual_band(width, 1)
