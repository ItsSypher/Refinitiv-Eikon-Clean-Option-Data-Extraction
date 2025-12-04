"""Stock price retrieval via yfinance with RIC-to-yfinance conversion."""

from __future__ import annotations

import datetime as dt
from typing import Optional

import yfinance as yf

from .utils import ric_to_yf


class StockPriceError(Exception):
    """Raised when a stock price cannot be retrieved."""


def fetch_close_price(ric: str, date: dt.date) -> float:
    """Fetch the closing price for the given RIC on (or after) the provided date.

    We query a short window [date, date+5 days] to accommodate non-trading days.
    Returns the first available close in the window.
    """

    symbol = ric_to_yf(ric)
    start = dt.datetime.combine(date, dt.time.min)
    end = start + dt.timedelta(days=6)  # inclusive window cushion

    ticker = yf.Ticker(symbol)
    hist = ticker.history(start=start, end=end, interval="1d")

    if hist.empty:
        raise StockPriceError(f"No price data found for {ric} ({symbol}) starting {date}")

    # Filter to dates >= target date and pick first available row
    hist = hist[hist.index.date >= date]
    if hist.empty:
        raise StockPriceError(f"No trading days found for {ric} ({symbol}) on/after {date}")

    close = hist.iloc[0].get("Close")
    if close is None:
        raise StockPriceError(f"Close price missing for {ric} ({symbol}) on {hist.index[0].date()}")
    return float(close)
