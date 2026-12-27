"""Download market data and build technical features."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from config import PERIOD, TICKER
from src.features import OHLCV_COLS, engineer_features

__all__ = ["OHLCV_COLS", "download_ohlcv", "engineer_features", "download_and_engineer_features"]


def download_ohlcv(ticker: str = TICKER, period: str = PERIOD) -> pd.DataFrame:
    """Download daily open, high, low, close, and volume."""
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No price data returned for {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    missing = [col for col in OHLCV_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[OHLCV_COLS].copy()


def download_and_engineer_features(ticker: str = TICKER, period: str = PERIOD) -> pd.DataFrame:
    """Download daily OHLCV data and add the model features."""
    return engineer_features(download_ohlcv(ticker, period))
