from pathlib import Path

import pandas as pd
import pytest

from quant_snippets.minute_vwap import minute_vwap


def test_minute_vwap_from_parquet(tmp_path: Path):
    ts = pd.to_datetime(
        [
            "2024-03-01 09:30:00",
            "2024-03-01 09:30:40",
            "2024-03-01 09:31:05",
            "2024-03-01 09:30:10",
        ]
    )
    df = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA", "AAA", "BBB"],
            "timestamp": ts,
            "price": [10.0, 12.0, 11.0, 20.0],
            "volume": [100, 300, 50, 10],
        }
    )
    path = tmp_path / "trades.parquet"
    df.to_parquet(path, index=False)
    out = minute_vwap(str(path))
    aaa_930 = out[(out["symbol"] == "AAA") & (out["minute"] == pd.Timestamp("2024-03-01 09:30:00"))]
    assert len(aaa_930) == 1
    assert aaa_930["volume"].iloc[0] == 400
    assert aaa_930["vwap"].iloc[0] == pytest.approx((10 * 100 + 12 * 300) / 400)
    # BBB is not mixed into AAA
    bbb = out[out["symbol"] == "BBB"]
    assert len(bbb) == 1
    assert bbb["vwap"].iloc[0] == pytest.approx(20.0)


def test_rejects_empty_path():
    with pytest.raises(ValueError):
        minute_vwap("")
