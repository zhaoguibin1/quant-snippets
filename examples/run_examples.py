#!/usr/bin/env python3
"""Run a synthetic demo of every public helper in this repo."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_snippets import (  # noqa: E402
    backtest,
    ewma_vol,
    minute_vwap,
    tag_trades_with_quotes,
    ticks_to_bars,
    volume_bars,
)


def demo_ewma():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0003, 0.012, size=15)
    sigma = ewma_vol(r, lam=0.94)
    print("EWMA volatility (last 3 sigmas):", np.round(sigma[-3:], 6))


def demo_asof():
    trades = pl.DataFrame(
        {
            "symbol": ["AAA", "AAA", "BBB"],
            "ts": [
                datetime(2024, 3, 1, 9, 30, 5),
                datetime(2024, 3, 1, 9, 30, 12),
                datetime(2024, 3, 1, 9, 30, 8),
            ],
            "price": [10.05, 9.99, 20.02],
        }
    )
    quotes = pl.DataFrame(
        {
            "symbol": ["AAA", "AAA", "BBB"],
            "ts": [
                datetime(2024, 3, 1, 9, 30, 0),
                datetime(2024, 3, 1, 9, 30, 10),
                datetime(2024, 3, 1, 9, 30, 0),
            ],
            "bid": [10.00, 9.98, 20.00],
            "ask": [10.04, 10.02, 20.06],
        }
    )
    out = tag_trades_with_quotes(trades, quotes)
    print("Trades tagged with prevailing mid side:")
    print(out.select("symbol", "ts", "price", "bid", "ask", "side"))


def demo_volume_and_time_bars():
    idx = pd.date_range("2024-03-01 09:30:00", periods=8, freq="15s")
    ticks = pd.DataFrame(
        {
            "price": [10.0, 10.2, 10.1, 10.3, 10.4, 10.2, 10.5, 10.6],
            "volume": [300, 400, 200, 500, 100, 400, 600, 150],
        },
        index=idx,
    )
    vb = volume_bars(ticks, bar_volume=1000)
    tb = ticks_to_bars(ticks, freq="1min")
    print("Volume bars:")
    print(vb)
    print("One-minute bars:")
    print(tb)


def demo_backtest():
    dates = pd.bdate_range("2024-01-02", periods=8)
    close = pd.DataFrame(
        {
            "AAA": [100, 101, 103, 102, 104, 106, 105, 107],
            "BBB": [50, 51, 50, 52, 53, 52, 54, 55],
        },
        index=dates,
    )
    signal = pd.DataFrame(
        {
            "AAA": [True, True, True, False, False, True, True, True],
            "BBB": [False, False, True, True, True, False, False, True],
        },
        index=dates,
    )
    tradable = pd.DataFrame(True, index=dates, columns=close.columns)
    out = backtest(signal, close, tradable, tradable, cost_bps=15.0)
    print("Vectorised backtest equity:")
    print(out[["gross", "turnover", "net", "equity", "n_held"]])


def demo_vwap(tmp: Path):
    df = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA", "AAA", "BBB"],
            "timestamp": pd.to_datetime(
                [
                    "2024-03-01 09:30:00",
                    "2024-03-01 09:30:20",
                    "2024-03-01 09:31:05",
                    "2024-03-01 09:30:10",
                ]
            ),
            "price": [10.0, 11.0, 10.5, 20.0],
            "volume": [100, 300, 50, 25],
        }
    )
    path = tmp / "demo_trades.parquet"
    df.to_parquet(path, index=False)
    print("Minute VWAP from Parquet:")
    print(minute_vwap(str(path)))


def main():
    print("=== EWMA volatility ===")
    demo_ewma()
    print("\n=== Quote as-of join ===")
    demo_asof()
    print("\n=== Volume and time bars ===")
    demo_volume_and_time_bars()
    print("\n=== A-share-style backtest ===")
    demo_backtest()
    print("\n=== DuckDB minute VWAP ===")
    demo_vwap(Path("/tmp"))
    print("\nAll examples finished.")


if __name__ == "__main__":
    main()
