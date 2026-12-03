"""Small, tested helpers for ticks, volatility, and vectorised backtests.

Each function is adapted from a public walkthrough on QuantCore Labs.
This package is for education and research, not investment advice.
"""

from .asof_join_quotes import tag_trades_with_quotes
from .ewma_volatility import ewma_vol
from .minute_vwap import minute_vwap
from .ticks_to_ohlcv import ticks_to_bars
from .vectorized_backtest import backtest, backtest_polars
from .volume_bars import volume_bars

__all__ = [
    "ewma_vol",
    "tag_trades_with_quotes",
    "volume_bars",
    "ticks_to_bars",
    "backtest",
    "backtest_polars",
    "minute_vwap",
]

__version__ = "0.1.0"
