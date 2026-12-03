"""Resample a trade tape into time bars with OHLCV, trade-value VWAP, and counts.

Empty bins are dropped. VWAP uses sum(price * volume) / sum(volume), which is
not the same as averaging a typical-price bar. Walkthrough:
https://quantcore-labs.com/code/pandas-tick-to-ohlcv/
"""

from __future__ import annotations

import pandas as pd


def ticks_to_bars(ticks: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """OHLCV, VWAP and trade count from a trade tape.

    ticks: DatetimeIndex, columns price and volume, sorted by time.
    Empty bins are dropped. VWAP is missing when the bin volume is 0.
    """
    if not isinstance(ticks.index, pd.DatetimeIndex):
        raise TypeError("ticks must be indexed by a DatetimeIndex")
    if not {"price", "volume"}.issubset(ticks.columns):
        raise ValueError("ticks need price and volume columns")
    ticks = ticks.sort_index()
    grouped = ticks.resample(freq)
    bars = grouped["price"].ohlc()
    bars["volume"] = grouped["volume"].sum()
    traded_value = (ticks["price"] * ticks["volume"]).resample(freq).sum()
    bars["vwap"] = traded_value / bars["volume"].where(bars["volume"] > 0)
    bars["trades"] = grouped["price"].count()
    return bars.dropna(subset=["open"])
