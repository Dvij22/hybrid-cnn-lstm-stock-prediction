"""Holiday-aware trading calendars for US and India tickers."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    if month == 12:
        cursor = pd.Timestamp(year=year + 1, month=1, day=1) - pd.Timedelta(days=1)
    else:
        cursor = pd.Timestamp(year=year, month=month + 1, day=1) - pd.Timedelta(days=1)
    while cursor.weekday() != weekday:
        cursor -= pd.Timedelta(days=1)
    return cursor


def _easter_sunday(year: int) -> pd.Timestamp:
    """Anonymous Gregorian algorithm for Western Easter."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return pd.Timestamp(year=year, month=month, day=day + 1)


def _observed(day: pd.Timestamp) -> pd.Timestamp:
    if day.weekday() == 5:
        return day - pd.Timedelta(days=1)
    if day.weekday() == 6:
        return day + pd.Timedelta(days=1)
    return day


def us_market_holidays(year: int) -> set[pd.Timestamp]:
    """NYSE full-day holidays, with weekend dates moved to the observed weekday."""
    holidays = {
        _observed(pd.Timestamp(year=year, month=1, day=1)),
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _easter_sunday(year) - pd.Timedelta(days=2),
        _last_weekday(year, 5, 0),
        _observed(pd.Timestamp(year=year, month=6, day=19)),
        _observed(pd.Timestamp(year=year, month=7, day=4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(pd.Timestamp(year=year, month=12, day=25)),
    }
    return {pd.Timestamp(day).normalize() for day in holidays}


def india_market_holidays(year: int) -> set[pd.Timestamp]:
    """Fixed NSE/BSE holidays. Lunar festivals are left out of this simple calendar."""
    holidays = {
        pd.Timestamp(year=year, month=1, day=26),
        pd.Timestamp(year=year, month=8, day=15),
        pd.Timestamp(year=year, month=10, day=2),
        pd.Timestamp(year=year, month=12, day=25),
    }
    return {pd.Timestamp(day).normalize() for day in holidays}


def is_india_ticker(ticker: str) -> bool:
    symbol = ticker.upper().strip()
    return symbol.endswith(".NS") or symbol.endswith(".BO")


def is_trading_day(day, ticker: str = "AAPL") -> bool:
    """Return True when the ticker's exchange is open on this calendar day."""
    stamp = pd.Timestamp(day).normalize()
    if stamp.weekday() >= 5:
        return False
    if is_india_ticker(ticker):
        holidays = india_market_holidays(stamp.year)
    else:
        # Observed New Year's Day can fall on December 31 of the previous year.
        holidays = (
            us_market_holidays(stamp.year - 1)
            | us_market_holidays(stamp.year)
            | us_market_holidays(stamp.year + 1)
        )
    return stamp not in holidays


def next_trading_days(from_date, n: int, ticker: str = "AAPL") -> list[pd.Timestamp]:
    """Return the next n exchange sessions after from_date."""
    dates, cursor = [], pd.Timestamp(from_date)
    while len(dates) < n:
        cursor += timedelta(days=1)
        if is_trading_day(cursor, ticker):
            dates.append(pd.Timestamp(cursor).normalize())
    return dates
