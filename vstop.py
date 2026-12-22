"""Weekly Volatility Stop: stocks whose stop has just turned up.

This is TradingView's built-in "Volatility Stop" (VStop) with length 20, source close and
multiplier 2, on weekly bars. A stock is listed when the VStop flips from down to up: in the
last completed week, or in the week in progress (which can still flip back before Friday's
close). The weekly bars come from history.py.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from history import week_is_complete

VSTOP_LENGTH = 20          # ATR length, in weeks
VSTOP_MULTIPLIER = 2.0     # stop distance in ATRs
ATR_CHECK_TOLERANCE = 0.03  # history counts as matching TradingView if weekly ATR(14) is within 3%


def volatility_stop(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    length: int = VSTOP_LENGTH, mult: float = VSTOP_MULTIPLIER) -> tuple[np.ndarray, np.ndarray]:
    """Port of TradingView's built-in Volatility Stop (source = close).

    atrM = nz(ta.atr(length) * mult, ta.tr); the stop trails max(close) - atrM in an uptrend and
    min(close) + atrM in a downtrend, never loosening; the trend flips when close crosses it.
    ta.atr is Wilder's RMA of true range, seeded with the simple mean of the first `length` values.
    """
    n = len(close)
    stop = np.full(n, np.nan)
    up = np.zeros(n, bool)
    prev_close = np.r_[np.nan, close[:-1]]
    tr_na = np.fmax(high - low, np.fmax(np.abs(high - prev_close), np.abs(low - prev_close)))
    tr_na[0] = np.nan                     # ta.tr: needs the previous close
    tr_atr = tr_na.copy()
    tr_atr[0] = high[0] - low[0]          # ta.atr uses ta.tr(true): first bar is high - low

    atr = np.nan
    hi = lo = close[0]
    s = np.nan
    trend, prev_trend = True, True
    for i in range(n):
        if i == length - 1:
            atr = tr_atr[:length].mean()
        elif i >= length:
            atr = (atr * (length - 1) + tr_atr[i]) / length
        atr_m = atr * mult if not np.isnan(atr) else tr_na[i]
        c = close[i]
        hi, lo = max(hi, c), min(lo, c)
        # Pine's math.max/min return na if either side is na, and nz() then falls back to the close
        cand = hi - atr_m if trend else lo + atr_m
        s = np.nan if np.isnan(s) or np.isnan(cand) else (max(s, cand) if trend else min(s, cand))
        if np.isnan(s):
            s = c
        trend = c - s >= 0.0
        if trend != prev_trend:
            hi = lo = c
            s = hi - atr_m if trend else lo + atr_m
        stop[i], up[i] = s, trend
        prev_trend = trend
    return stop, up


def wilder_atr_series(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    """ta.atr(length) at every bar (NaN until it has `length` bars)."""
    prev = np.r_[np.nan, close[:-1]]
    tr = np.fmax(high - low, np.fmax(np.abs(high - prev), np.abs(low - prev)))
    tr[0] = high[0] - low[0]
    out = np.full(len(tr), np.nan)
    if len(tr) < length:
        return out
    atr = tr[:length].mean()
    out[length - 1] = atr
    for i in range(length, len(tr)):
        atr = (atr * (length - 1) + tr[i]) / length
        out[i] = atr
    return out


def atr_check(atr14: float, row: dict) -> tuple[float, bool]:
    """How far the weekly ATR(14) from this history is from TradingView's, in %, and whether
    that is within ATR_CHECK_TOLERANCE. Yahoo's history sometimes has bad bars TradingView doesn't."""
    tv_atr = row.get("ATR|1W")
    gap = (atr14 / tv_atr - 1) * 100 if tv_atr and np.isfinite(atr14) else float("nan")
    return gap, bool(np.isfinite(gap) and abs(gap) <= ATR_CHECK_TOLERANCE * 100)


def flip_record(df: pd.DataFrame, stop: np.ndarray, up: np.ndarray, now: datetime) -> dict | None:
    """The VStop page's fields if the stop turned up in the week in progress or the last
    completed week, else None."""
    closes = df["Close"].to_numpy(float)
    last = len(df) - 1
    live = not week_is_complete(df.index[last], now)
    # check the week in progress first, then the last completed week
    for i, kind in ((last, "live" if live else "done"), (last - 1 if live else None, "done")):
        if i is None or i < 1 or not (up[i] and not up[i - 1]):
            continue
        below = 0
        while i - 1 - below >= 0 and not up[i - 1 - below]:
            below += 1
        return {
            "week": kind,
            "flip_week": df.index[i].strftime("%Y-%m-%d"),
            "weeks_below": below,
            "flip_week_pct": (closes[i] / closes[i - 1] - 1) * 100,
            "vstop": stop[last],
            "last_close": closes[last],
            "vs_vstop": (closes[last] / stop[last] - 1) * 100,
            "up_now": bool(up[last]),
        }
    return None
