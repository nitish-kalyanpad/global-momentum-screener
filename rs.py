"""Weekly Relative Strength against the S&P 500.

This is TradingView's "RS" (Relative Strength) indicator with comparative symbol SP:SPX,
period 50 and timeframe "Chart", on a weekly chart:

    RS = (close / close[50]) / (SPX / SPX[50]) - 1

where SPX is the S&P 500's close for the same weekly bar. Both are in their own currency, as in
the indicator (no FX conversion). Above zero means the stock has done better than the S&P 500
over the last 50 weeks. The latest bar is the week in progress, as on the chart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RS_PERIOD = 50                # weekly bars
RS_BENCHMARK = "SP:SPX"       # TradingView symbol
RS_BENCHMARK_YAHOO = "^GSPC"  # Yahoo symbol


def rs_series(close: pd.Series, spx: pd.Series) -> np.ndarray:
    """RS at every one of the stock's weekly bars (NaN for the first RS_PERIOD)."""
    # the S&P 500's close for each of the stock's weekly bars (its last one, if it had none that week)
    bench = spx.reindex(close.index, method="ffill")
    return ((close / close.shift(RS_PERIOD)) / (bench / bench.shift(RS_PERIOD)) - 1).to_numpy(float)


def rs_record(close: pd.Series, rs: np.ndarray) -> dict | None:
    """The RS page's fields for the latest bar, or None without enough history."""
    if len(rs) < 2 or not np.isfinite(rs[-1]):
        return None
    above = 0
    if rs[-1] > 0:
        while above < len(rs) and rs[-1 - above] > 0:
            above += 1
    return {
        "rs": rs[-1],
        "rs_prev": rs[-2],
        "weeks_above": above,
        "crossed": bool(rs[-1] > 0 and np.isfinite(rs[-2]) and rs[-2] <= 0),
        "perf_50w": (close.iloc[-1] / close.iloc[-1 - RS_PERIOD] - 1) * 100,
        "last_close": close.iloc[-1],
    }
