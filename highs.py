"""New highs after many years: stocks whose weekly high has gone above a peak set years earlier.

A break is a week whose high is above every earlier weekly high, where the highest of those
(the old high) was set at least MIN_YEARS before. A stock is listed when it broke out within the
last RECENT_WEEKS weekly bars (the week in progress included) and its latest close is still
above the old high, so a one-week poke that failed drops out.

Weekly bars come from history.py: up to 10 years from Yahoo, split-adjusted but not
dividend-adjusted, extended with TradingView's latest weekly bar. An old high in the first few
weeks of a stock's history may be older still (or be its listing week), so it is marked
open-ended and shown as "at least" that many years.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

MIN_YEARS = 2.0          # the old high must be at least this old when the stock breaks above it
RECENT_WEEKS = 13        # breaks within this many weekly bars are listed
WEEKS_PER_YEAR = 52.18
START_WEEKS = 4          # an old high this close to the start of the history may be older still


def old_high_breaks(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each week: whether its high broke above every earlier high whose highest was set at
    least MIN_YEARS earlier, and the index of that highest earlier high."""
    n = len(h)
    hh = np.where(np.isfinite(h), h, -np.inf)
    running = np.maximum.accumulate(hh)
    at = np.maximum.accumulate(np.where(hh >= running, np.arange(n), 0))  # where the running high was set
    prev_high = np.r_[-np.inf, running[:-1]]
    prev_at = np.r_[0, at[:-1]]
    brk = (hh > prev_high) & np.isfinite(prev_high) & (np.arange(n) - prev_at >= MIN_YEARS * WEEKS_PER_YEAR)
    return brk, prev_at


def high_record(idx: pd.DatetimeIndex, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                brk: np.ndarray, prev_at: np.ndarray, complete: int) -> dict | None:
    """The latest break within RECENT_WEEKS, if the stock still closes above the old high."""
    n = len(c)
    first = max(0, n - RECENT_WEEKS)
    hits = np.flatnonzero(brk[first:])
    if not len(hits):
        return None
    b = first + int(hits[-1])
    p = int(prev_at[b])
    old = float(h[p])
    if not (np.isfinite(c[-1]) and c[-1] > old):
        return None
    between = l[p + 1:b]
    between = between[np.isfinite(between)]
    new_high = float(np.nanmax(h[b:]))
    return {
        "old_high": old,
        "old_date": idx[p].strftime("%Y-%m-%d"),
        "years": (b - p) / WEEKS_PER_YEAR,
        "open_ended": p < START_WEEKS,
        "history_years": n / WEEKS_PER_YEAR,
        "break_date": idx[b].strftime("%Y-%m-%d"),
        "weeks_ago": n - 1 - b,
        "live": b >= complete,
        "above_old": (c[-1] / old - 1) * 100,
        "new_high": new_high,
        "off_high": (c[-1] / new_high - 1) * 100,
        "depth": (1 - between.min() / old) * 100 if len(between) else None,
        "last_close": float(c[-1]),
    }
