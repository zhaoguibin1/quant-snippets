import numpy as np
import pandas as pd
import pytest

from quant_snippets.volume_bars import volume_bars


def test_completing_trade_stays_in_the_bar():
    # Volumes 3, 3, 4 with threshold 5: the second trade completes (and
    # exceeds) the first bar and must stay there. cumsum//5 would be wrong.
    idx = pd.date_range("2024-03-01 09:30:00", periods=3, freq="1s")
    ticks = pd.DataFrame(
        {"price": [10.0, 11.0, 12.0], "volume": [3.0, 3.0, 4.0]}, index=idx
    )
    bars = volume_bars(ticks, bar_volume=5)
    assert list(bars["volume"]) == [6.0, 4.0]
    assert bars.loc[0, "open"] == 10.0
    assert bars.loc[0, "close"] == 11.0
    assert bars.loc[0, "high"] == 11.0
    assert bars.loc[1, "open"] == 12.0
    assert bars.loc[1, "volume"] == 4.0  # short final bar is kept
    assert bars.loc[0, "end_time"] == idx[1]
    assert bars.loc[1, "end_time"] == idx[2]


def test_wrong_formula_would_split_the_crossing_trade():
    ticks = pd.DataFrame({"price": [1.0, 2.0, 3.0], "volume": [3.0, 3.0, 4.0]})
    bars = volume_bars(ticks, 5)
    vol = ticks["volume"].to_numpy()
    wrong_ids = np.floor(np.cumsum(vol)) // 5
    # Wrong formula assigns the second trade to a new bar.
    assert list(wrong_ids) == [0, 1, 2]
    assert len(bars) == 2


def test_empty_and_validation():
    empty = pd.DataFrame(columns=["price", "volume"])
    out = volume_bars(empty, 100)
    assert list(out.columns) == ["end_time", "open", "high", "low", "close", "volume"]
    assert len(out) == 0
    ticks = pd.DataFrame({"price": [1.0], "volume": [1.0]})
    with pytest.raises(ValueError):
        volume_bars(ticks, 0)
    with pytest.raises(ValueError):
        volume_bars(pd.DataFrame({"price": [1.0], "volume": [-1.0]}), 10)
    with pytest.raises(ValueError):
        volume_bars(pd.DataFrame({"price": [1.0]}), 10)
