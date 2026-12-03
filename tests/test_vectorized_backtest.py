import numpy as np
import pandas as pd
import polars as pl
import pytest

from quant_snippets.vectorized_backtest import backtest, backtest_polars


def _always(index, columns, value=True):
    return pd.DataFrame(value, index=index, columns=columns)


def test_equal_weight_costs_and_stuck_at_limit_down():
    dates = pd.bdate_range("2024-01-02", periods=5)
    cols = ["AAA", "BBB"]
    # Closes: both 100, then AAA +10%, BBB flat thereafter.
    close = pd.DataFrame(
        [[100, 100], [110, 100], [110, 100], [110, 100], [110, 100]],
        index=dates,
        columns=cols,
    )
    signal = _always(dates, cols, False)
    signal.loc[dates[0], "AAA"] = True  # want AAA from close of day 0
    tradable_buy = _always(dates, cols, True)
    tradable_sell = _always(dates, cols, True)
    # Cannot sell AAA on day 2 (limit-down / suspension)
    tradable_sell.loc[dates[2], "AAA"] = False
    signal.loc[dates[1]:, "AAA"] = False  # want out from day 1 onward

    out = backtest(signal, close, tradable_buy, tradable_sell, cost_bps=10.0)
    # want day1 = signal day0 = True, buy at close day1, earn ret day2 (which is 0)
    # Day 1: enter AAA at close 110. Turnover = 1, net = 0 - 10bp
    assert out.loc[dates[1], "turnover"] == pytest.approx(1.0)
    assert out.loc[dates[1], "net"] == pytest.approx(-10.0 / 1e4)
    # Day 2: want is False but cannot sell, still held, turnover 0, ret 0
    assert out.loc[dates[2], "n_held"] == 1
    assert out.loc[dates[2], "turnover"] == pytest.approx(0.0)
    # Day 3: can sell, exit, turnover 1
    assert out.loc[dates[3], "n_held"] == 0
    assert out.loc[dates[3], "turnover"] == pytest.approx(1.0)


def test_lookahead_probe_next_day_return_is_not_earned():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-02", periods=260)
    cols = ["X", "Y", "Z"]
    rets = rng.normal(0, 0.01, size=(len(dates), 3))
    close = (1 + pd.DataFrame(rets, index=dates, columns=cols)).cumprod() * 100
    ret = close.pct_change(fill_method=None)
    tradable = _always(dates, cols, True)

    # Signal at t uses r[t+1]. This timing cannot capture it.
    sig_next = (ret.shift(-1) > 0).fillna(False)
    out_next = backtest(sig_next, close, tradable, tradable, cost_bps=0.0)
    # Signal at t uses r[t+2]. This timing does capture it.
    sig_two = (ret.shift(-2) > 0).fillna(False)
    out_two = backtest(sig_two, close, tradable, tradable, cost_bps=0.0)

    assert out_next["gross"].mean() == pytest.approx(0.0, abs=5e-4)
    assert out_two["gross"].mean() > 0.003  # material, not noise


def test_polars_matches_pandas_when_always_tradable():
    dates = pd.bdate_range("2024-01-02", periods=8)
    cols = ["AAA", "BBB"]
    close = pd.DataFrame(
        {
            "AAA": [100, 101, 102, 101, 103, 104, 104, 105],
            "BBB": [50, 50, 51, 52, 51, 50, 51, 52],
        },
        index=dates,
    )
    signal = pd.DataFrame(
        {
            "AAA": [True, True, False, False, True, True, False, False],
            "BBB": [False, True, True, True, False, False, True, True],
        },
        index=dates,
    )
    tradable = _always(dates, cols, True)
    pd_out = backtest(signal, close, tradable, tradable, cost_bps=15.0)

    rows = []
    for code in cols:
        for dt in dates:
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "close": float(close.loc[dt, code]),
                    "signal": bool(signal.loc[dt, code]),
                }
            )
    pl_out = backtest_polars(pl.DataFrame(rows), cost_bps=15.0).to_pandas()
    pl_out["date"] = pd.to_datetime(pl_out["date"])
    pl_out = pl_out.set_index("date").sort_index()
    for col in ["gross", "turnover", "net", "equity"]:
        np.testing.assert_allclose(
            pl_out[col].to_numpy(), pd_out[col].to_numpy(), atol=1e-12, rtol=0
        )
