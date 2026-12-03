# quant-snippets

A small set of tested Python helpers for jobs that show up constantly in research code: tagging trades with the prevailing quote, building volume and time bars, EWMA volatility, minute VWAP from Parquet, and a daily backtest that respects A-share trading constraints.

Each function is short, has no hidden I/O, and is covered by tests in `tests/`. The algorithms are adapted from the public walk-throughs on [QuantCore Labs](https://quantcore-labs.com/code/); the notes below link to the page that explains the timing, the formulas, and the failure modes.

This repository is for education and research. It is not investment advice.

## Requirements

Python 3.9+ and the packages in `pyproject.toml`: `numpy`, `pandas`, `polars`, `numba`, and `duckdb`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # includes pytest and pyarrow for the Parquet demo
pytest
python examples/run_examples.py
```

## Snippets

### RiskMetrics EWMA volatility (Numba)

`ewma_vol(returns, lam=0.94)` recurses at compiled speed. The variance at time `t` uses only `returns[:t]`, so a return is never scored with a volatility that already includes it. `lam=0.94` is the usual daily RiskMetrics default, not an estimate fitted to your sample.

See the recursion, the half-life, and why the index should not be “fixed”: [RiskMetrics EWMA Volatility in Numba](https://quantcore-labs.com/code/numba-ewma-volatility/).

### Attach the prevailing quote to each trade (Polars)

`tag_trades_with_quotes(trades, quotes, tolerance=None)` does a backward, per-symbol as-of join and labels each trade above, below, or at the mid. Exact timestamp matches are kept. A missing `side` means there was no usable quote at or before the trade. This is a mid rule, not a full Lee-Ready tick test; pass `tolerance` if a stale quote should not count.

Write-up: [Attach the Prevailing Quote to Each Trade](https://quantcore-labs.com/code/polars-asof-join-quotes/).

### Equal-volume bars (pandas)

`volume_bars(ticks, bar_volume)` builds OHLCV bars of about `bar_volume` traded units. The trade that crosses a multiple stays in the bar it completes — the bar id is `floor(cumsum(volume) - volume) // bar_volume`, not `cumsum(volume) // bar_volume`. Trades are not split. The leftover short bar is kept.

Why the off-by-one matters: [Equal-Volume Bars from a Trade Tape](https://quantcore-labs.com/code/pandas-volume-bars/).

### Tick tape to time bars (pandas)

`ticks_to_bars(ticks, freq="1min")` resamples a `DatetimeIndex` tape to OHLCV, a trade-value VWAP, and a trade count. Empty bins are dropped. VWAP is `sum(price * volume) / sum(volume)`, which is not the same as averaging a typical-price bar.

Walk-through: [Resample Trade Ticks to OHLCV and VWAP Bars](https://quantcore-labs.com/code/pandas-tick-to-ohlcv/).

### Vectorised daily backtest with A-share constraints

`backtest(signal, close, tradable_buy, tradable_sell, cost_bps=15.0)` is a long-only, equal-weight backtest over a dates-by-stocks panel. The Python loop runs over sessions only; every step inside is vectorised across the universe. A signal formed at the close of `t` is ordered at the close of `t+1` and first earns the next close-to-close return. Limit-up, limit-down and suspensions are passed in as `tradable_buy` / `tradable_sell` — a name you cannot sell stays in the portfolio. `backtest_polars` covers the always-tradable case on long data.

Timing and the look-ahead probes: [Vectorised Daily Backtest with A-share Trading Constraints](https://quantcore-labs.com/code/vectorized-backtest/).

### Minute VWAP from Parquet (DuckDB)

`minute_vwap(parquet_glob)` runs a `time_bucket` aggregation per symbol. The path is a bound parameter, not an f-string in SQL. Despite the historical slug on the explanation page, the query is an aggregation, not an as-of join.

See the SQL and the parameter binding: [Per-Symbol Minute VWAP in DuckDB](https://quantcore-labs.com/code/duckdb-asof-vwap/).

## License

MIT. See [LICENSE](LICENSE).

© 2026 QuantCore Labs
