"""Stocks beating the S&P 500: weekly Relative Strength above zero.

This is TradingView's "RS" (Relative Strength) indicator with comparative symbol SP:SPX,
period 50 and timeframe "Chart", on a weekly chart:

    RS = (close / close[50]) / (SPX / SPX[50]) - 1

where SPX is the S&P 500's close for the same weekly bar. Both are in their own currency, as in
the indicator (no FX conversion). Above zero means the stock has done better than the S&P 500
over the last 50 weeks. The latest bar is the week in progress, as on the chart.

The weekly bars are the ones downloaded for the VStop page (see vstop.py).
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

import vstop

RS_PERIOD = 50              # weekly bars
RS_BENCHMARK = "SP:SPX"     # TradingView symbol, for the week in progress
RS_BENCHMARK_YAHOO = "^GSPC"  # Yahoo symbol, for past weeks


def benchmark_row(scan_url: str) -> dict:
    """TradingView's bar for the current week of the benchmark, in the shape vstop expects."""
    columns = ["high|1W", "low|1W", "close|1W", "close[1]|1W"]
    response = requests.post(
        scan_url,
        json={"markets": [], "symbols": {"tickers": [RS_BENCHMARK]}, "columns": columns, "range": [0, 1]},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json().get("data") or []
    return dict(zip(columns, data[0]["d"])) if data else {}


def above_zero(universe: pd.DataFrame, bars: dict[str, pd.DataFrame], bench: dict,
               now: datetime | None = None) -> tuple[pd.DataFrame, float]:
    """Stocks whose RS is above zero on the latest weekly bar, and the benchmark's 50-week change in %."""
    now = now or datetime.now(timezone.utc)
    spx = vstop.weekly_frame({"yahoo": RS_BENCHMARK_YAHOO, **bench}, bars, now)
    if spx is None or len(spx) <= RS_PERIOD:
        raise RuntimeError("no S&P 500 history from Yahoo")
    spx = spx["Close"]
    out = []
    for row in universe.to_dict("records"):
        df = vstop.weekly_frame(row, bars, now)
        if df is None or len(df) <= RS_PERIOD + 1:
            continue
        close = df["Close"]
        # the S&P 500's close for each of the stock's weekly bars (its last one, if it had none that week)
        bench_close = spx.reindex(close.index, method="ffill")
        rs = ((close / close.shift(RS_PERIOD)) / (bench_close / bench_close.shift(RS_PERIOD)) - 1).to_numpy(float)
        if not np.isfinite(rs[-1]) or rs[-1] <= 0:
            continue
        weeks_above = 0
        while weeks_above < len(rs) and rs[-1 - weeks_above] > 0:
            weeks_above += 1
        atr_gap, matches_tv = vstop.atr_check(df, row)
        out.append({
            **row,
            "rs": rs[-1],
            "rs_prev": rs[-2],
            "weeks_above": weeks_above,
            "crossed": bool(np.isfinite(rs[-2]) and rs[-2] <= 0),
            "perf_50w": (close.iloc[-1] / close.iloc[-1 - RS_PERIOD] - 1) * 100,
            "last_close": close.iloc[-1],
            "live": not vstop.week_is_complete(close.index[-1], now),
            "atr_gap": atr_gap,
            "matches_tv": matches_tv,
        })
    spx_50w = (spx.iloc[-1] / spx.iloc[-1 - RS_PERIOD] - 1) * 100
    return pd.DataFrame(out), float(spx_50w)


def run(scan_url: str, universe: pd.DataFrame, bars: dict[str, pd.DataFrame], info: dict) -> tuple[pd.DataFrame, dict]:
    rows, spx_50w = above_zero(universe, bars, benchmark_row(scan_url))
    meta = {**info, "period": RS_PERIOD, "benchmark": RS_BENCHMARK, "spx_50w": spx_50w}
    crossed = int(rows["crossed"].sum()) if len(rows) else 0
    print(f"RS: {len(rows)} above zero vs SPX ({crossed} just crossed); SPX 50-week {spx_50w:+.2f}%",
          file=sys.stderr)
    return rows, meta
