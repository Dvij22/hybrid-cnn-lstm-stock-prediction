"""Decision-time return and volatility features. Prices stay on the frame for charts."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pandas_ta as ta

from config import FEATURE_COLS, TARGET_COL, WINDOW_SIZE

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def currency_symbol(ticker: str) -> str:
    """Return the display currency symbol for a Yahoo ticker."""
    symbol = ticker.upper().strip()
    if symbol.endswith(".NS") or symbol.endswith(".BO"):
        return "₹"
    return "$"


def feature_hash(feature_cols: list[str] | None = None, window_size: int = WINDOW_SIZE) -> str:
    """Stable hash of the model feature contract."""
    cols = feature_cols or list(FEATURE_COLS)
    payload = f"{window_size}|{TARGET_COL}|{','.join(cols)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def engineer_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Add return, volatility, RSI, and volume features using only data through each row."""
    df = ohlcv[OHLCV_COLS].copy()
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    for lag in (1, 2, 3):
        df[f"Lag_Return_{lag}"] = df["Log_Return"].shift(lag)
    df["Realized_Vol_10"] = df["Log_Return"].rolling(10).std()
    df["RSI_14"] = ta.rsi(df["Close"], length=14)
    volume_mean = df["Volume"].rolling(20).mean()
    volume_std = df["Volume"].rolling(20).std()
    df["Volume_Z_20"] = np.where(volume_std > 0, (df["Volume"] - volume_mean) / volume_std, 0.0)
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
    df.dropna(inplace=True)

    missing = [col for col in FEATURE_COLS + [TARGET_COL, "Close"] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def reconstruct_closes(prev_close, log_returns) -> np.ndarray:
    """Convert predicted log returns back to prices for charts and scoring."""
    previous = np.asarray(prev_close, dtype=float)
    returns = np.asarray(log_returns, dtype=float)
    return previous * np.exp(returns)


def append_close_bar(ohlcv: pd.DataFrame, date, close: float) -> pd.DataFrame:
    """Append a close-only bar so recursive return features can be rebuilt."""
    prev_close = float(ohlcv["Close"].iloc[-1])
    volume = float(ohlcv["Volume"].iloc[-1])
    row = pd.DataFrame(
        {
            "Open": [prev_close],
            "High": [max(prev_close, float(close))],
            "Low": [min(prev_close, float(close))],
            "Close": [float(close)],
            "Volume": [volume],
        },
        index=[pd.Timestamp(date)],
    )
    return pd.concat([ohlcv[OHLCV_COLS], row])
