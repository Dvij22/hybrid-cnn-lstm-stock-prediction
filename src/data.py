"""Download market data and build technical features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf

from config import FEATURE_COLS, PERIOD, TICKER

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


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


def engineer_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Add log return, RSI, ATR, and lagged returns to an OHLCV table."""
    df = ohlcv[OHLCV_COLS].copy()
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    for lag in (1, 2, 3):
        df[f"Lag_Return_{lag}"] = df["Log_Return"].shift(lag)

    df["RSI_14"] = ta.rsi(df["Close"], length=14)
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
    df.dropna(inplace=True)

    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def download_and_engineer_features(ticker: str = TICKER, period: str = PERIOD) -> pd.DataFrame:
    """Download daily OHLCV data and add the model features."""
    return engineer_features(download_ohlcv(ticker, period))
