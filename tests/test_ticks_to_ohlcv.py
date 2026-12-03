import numpy as np
import pandas as pd
import pytest

from quant_snippets.ticks_to_ohlcv import ticks_to_bars


def test_ohlcv_vwap_and_empty_minutes_dropped():
    idx = pd.to_datetime(
        [
            "2024-03-01 09:30:00",
            "2024-03-01 09:30:20",
            "2024-03-01 09:31:10",
            "2024-03-01 09:33:00",  # 09:32 is empty and must disappear
        ]
    )
    ticks = pd.DataFrame(
        {"price": [10.0, 11.0, 12.0, 13.0], "volume": [100, 300, 50, 10]},
        index=idx,
    )
    bars = ticks_to_bars(ticks, "1min")
    assert list(bars.index) == list(
        pd.to_datetime(
            ["2024-03-01 09:30:00", "2024-03-01 09:31:00", "2024-03-01 09:33:00"]
        )
    )
    first = bars.iloc[0]
    assert first["open"] == 10.0
    assert first["high"] == 11.0
    assert first["low"] == 10.0
    assert first["close"] == 11.0
    assert first["volume"] == 400
    assert first["trades"] == 2
    assert first["vwap"] == pytest.approx((10 * 100 + 11 * 300) / 400)


def test_requires_datetime_index():
    ticks = pd.DataFrame({"price": [1.0], "volume": [1.0]})
    with pytest.raises(TypeError):
        ticks_to_bars(ticks)
