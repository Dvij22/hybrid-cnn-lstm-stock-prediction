"""Live Indian market quotes for the dashboard ticker board."""

from __future__ import annotations

import time

import pandas as pd
import yfinance as yf

INDIA_BOARD = [
    {"symbol": "^NSEI", "label": "NIFTY 50", "kind": "index"},
    {"symbol": "^BSESN", "label": "SENSEX", "kind": "index"},
    {"symbol": "RELIANCE.NS", "label": "RELIANCE", "kind": "stock"},
    {"symbol": "TCS.NS", "label": "TCS", "kind": "stock"},
    {"symbol": "INFY.NS", "label": "INFY", "kind": "stock"},
    {"symbol": "HDFCBANK.NS", "label": "HDFC BANK", "kind": "stock"},
    {"symbol": "ICICIBANK.NS", "label": "ICICI BANK", "kind": "stock"},
    {"symbol": "SBIN.NS", "label": "SBIN", "kind": "stock"},
]

_CACHE: dict = {"expires": 0.0, "payload": None}
_CACHE_SECONDS = 60


def _close_series(frame: pd.DataFrame, symbol: str) -> pd.Series:
    if isinstance(frame.columns, pd.MultiIndex):
        if ("Close", symbol) in frame.columns:
            return frame[("Close", symbol)].dropna()
        close = frame["Close"]
        if isinstance(close, pd.DataFrame) and symbol in close.columns:
            return close[symbol].dropna()
    if "Close" in frame.columns:
        return frame["Close"].dropna()
    raise ValueError(f"No close prices for {symbol}")


def fetch_india_board() -> dict:
    """Return last close and daily change for the Indian ticker board."""
    now = time.time()
    if _CACHE["payload"] is not None and now < _CACHE["expires"]:
        return _CACHE["payload"]

    symbols = [item["symbol"] for item in INDIA_BOARD]
    frame = yf.download(symbols, period="5d", progress=False, auto_adjust=True, threads=False)
    quotes = []
    for item in INDIA_BOARD:
        try:
            closes = _close_series(frame, item["symbol"])
            if closes.empty:
                raise ValueError("empty")
            last = float(closes.iloc[-1])
            previous = float(closes.iloc[-2]) if len(closes) > 1 else last
            change = last - previous
            change_pct = (change / previous) * 100 if previous else 0.0
            quotes.append(
                {
                    **item,
                    "price": round(last, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                    "date": closes.index[-1].strftime("%Y-%m-%d"),
                    "currency": "INR" if item["kind"] == "stock" else "INDEX",
                    "trainable": item["kind"] == "stock",
                }
            )
        except Exception:
            quotes.append(
                {
                    **item,
                    "price": None,
                    "change": None,
                    "change_pct": None,
                    "date": None,
                    "currency": "INR" if item["kind"] == "stock" else "INDEX",
                    "trainable": item["kind"] == "stock",
                }
            )

    payload = {
        "market": "India",
        "updated": quotes[0]["date"] if quotes else None,
        "quotes": quotes,
    }
    _CACHE["payload"] = payload
    _CACHE["expires"] = now + _CACHE_SECONDS
    return payload
