from datetime import datetime, timedelta

import polars as pl
import pytest

from quant_snippets.asof_join_quotes import tag_trades_with_quotes


def _ts(*hms):
    h, m, s = hms
    return datetime(2024, 3, 1, h, m, s)


def test_mid_rule_and_per_symbol_backward_join():
    trades = pl.DataFrame(
        {
            "symbol": ["A", "A", "B", "A"],
            "ts": [_ts(10, 0, 5), _ts(10, 0, 10), _ts(10, 0, 8), _ts(9, 59, 0)],
            "price": [10.05, 10.00, 20.10, 9.50],
        }
    )
    quotes = pl.DataFrame(
        {
            "symbol": ["A", "A", "B"],
            "ts": [_ts(10, 0, 0), _ts(10, 0, 9), _ts(10, 0, 7)],
            "bid": [10.00, 9.99, 20.00],
            "ask": [10.04, 10.01, 20.08],
        }
    )
    out = tag_trades_with_quotes(trades, quotes).sort("ts")
    # 09:59 trade has no prior A quote
    early = out.filter(pl.col("ts") == _ts(9, 59, 0)).row(0, named=True)
    assert early["bid"] is None and early["side"] is None
    # 10:00:05 uses 10:00:00 quote, mid=10.02, price 10.05 -> +1
    hit = out.filter(pl.col("ts") == _ts(10, 0, 5)).row(0, named=True)
    assert hit["bid"] == pytest.approx(10.00)
    assert hit["side"] == 1
    # 10:00:10 uses the later quote, mid=10.00, price equals mid -> 0
    mid_hit = out.filter(pl.col("ts") == _ts(10, 0, 10)).row(0, named=True)
    assert mid_hit["ask"] == pytest.approx(10.01)
    assert mid_hit["side"] == 0
    # B is not given A's quote
    b = out.filter(pl.col("symbol") == "B").row(0, named=True)
    assert b["bid"] == pytest.approx(20.00)
    assert b["side"] == 1


def test_exact_timestamp_match_is_allowed():
    ts = _ts(10, 0, 0)
    quotes = pl.DataFrame(
        {"symbol": ["A"], "ts": [ts], "bid": [9.88], "ask": [9.92]}
    )
    # Exact timestamp matches are used (mid = 9.90).
    below = tag_trades_with_quotes(
        pl.DataFrame({"symbol": ["A"], "ts": [ts], "price": [9.89]}), quotes
    )
    at_mid = tag_trades_with_quotes(
        pl.DataFrame({"symbol": ["A"], "ts": [ts], "price": [9.90]}), quotes
    )
    assert below["side"][0] == -1
    assert at_mid["side"][0] == 0
    assert below["bid"][0] == 9.88


def test_tolerance_drops_stale_quotes():
    trades = pl.DataFrame(
        {"symbol": ["A"], "ts": [_ts(11, 0, 0)], "price": [10.0]}
    )
    quotes = pl.DataFrame(
        {
            "symbol": ["A"],
            "ts": [_ts(10, 0, 0)],
            "bid": [9.9],
            "ask": [10.1],
        }
    )
    stale = tag_trades_with_quotes(trades, quotes, tolerance=timedelta(seconds=1))
    assert stale["side"][0] is None
    fresh = tag_trades_with_quotes(trades, quotes, tolerance=timedelta(hours=2))
    assert fresh["side"][0] == 0


def test_missing_columns_raise():
    trades = pl.DataFrame({"symbol": ["A"], "ts": [_ts(10, 0, 0)]})
    quotes = pl.DataFrame(
        {"symbol": ["A"], "ts": [_ts(10, 0, 0)], "bid": [1.0], "ask": [2.0]}
    )
    with pytest.raises(ValueError):
        tag_trades_with_quotes(trades, quotes)
