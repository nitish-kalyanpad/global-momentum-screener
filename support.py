"""Stocks that have pulled back to a support level.

Four kinds of support, on weekly bars (the ones downloaded for the VStop page, see vstop.py):

- Swing low: a weekly low with higher lows for PIVOT_WEEKS weeks either side, from the last
  SWING_LOOKBACK weeks. Lows within CLUSTER_ATR of each other are one level, and the number of
  lows in it is its touches. The level must not have been broken: no weekly close more than
  BROKEN_ATR below it since its last touch.
- Breakout retest: a weekly swing high that price later closed above (within the last
  BREAKOUT_LOOKBACK weeks) and then moved at least AWAY_ATR beyond, and has now come back to.
- Moving average: the 50-day or 200-day simple moving average (TradingView's), while it is rising.
- VStop: TradingView's weekly Volatility Stop (20, 2x) while it points up, as on the VStop page.

A stock is at a level when the latest weekly close is at or above it and either within NEAR_ATR
of it, or the week's low reached it and the close is within HELD_MAX_ATR (it was tested and held).
It must also have pulled back: at least PULLBACK_ATR below its highest high of the last
PULLBACK_WEEKS weeks. Distances are in weekly ATR(14), TradingView's, so they mean the same for
quiet and volatile stocks. The latest bar is the week in progress.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import vstop

PIVOT_WEEKS = 3          # weeks either side of a swing low or high
SWING_LOOKBACK = 156     # weeks of history searched for swing lows (3 years)
CLUSTER_ATR = 0.5        # swing lows this close together are one level
BROKEN_ATR = 1.0         # a weekly close this far below a level breaks it
BREAKOUT_LOOKBACK = 52   # the breakout above an old high must be this recent
AWAY_ATR = 1.0           # ...and price must have moved this far above the old high since
NEAR_ATR = 0.25          # at a level: close within this distance above it
HELD_MAX_ATR = 0.75      # ...or the week's low reached it and the close is within this distance
PULLBACK_WEEKS = 13      # the pullback is measured from the highest high of these weeks
PULLBACK_ATR = 2.0       # ...and must be at least this deep
KINDS = ("sw", "br", "ma", "vs")


def pivots(values: np.ndarray, k: int, low: bool) -> list[int]:
    """Bars with k bars either side that are all higher (low=True) or lower (low=False)."""
    if len(values) < 2 * k + 1:
        return []
    win = np.lib.stride_tricks.sliding_window_view(values, 2 * k + 1)
    mid = win[:, k]
    side = np.delete(win, k, axis=1)
    with np.errstate(invalid="ignore"):
        hit = mid < side.min(axis=1) if low else mid > side.max(axis=1)
    hit &= ~np.isnan(win).any(axis=1)
    return (np.nonzero(hit)[0] + k).tolist()


def at_level(level: float, close: float, week_low: float, atr: float) -> tuple[bool, bool, float]:
    """Whether the latest week is at this level, whether it tested and held it, and the
    distance from the close down to the level in ATRs."""
    if not np.isfinite(level) or close < level:
        return False, False, float("nan")
    dist = (close - level) / atr
    held = week_low <= level
    return dist <= NEAR_ATR or (held and dist <= HELD_MAX_ATR), held, dist


def swing_support(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: float) -> tuple[float, int] | None:
    """The nearest unbroken swing-low level at or below the close, and its touches."""
    start = max(0, len(l) - SWING_LOOKBACK)
    lows = [(l[i], i) for i in pivots(l, PIVOT_WEEKS, low=True) if i >= start]
    if not lows:
        return None
    lows.sort()
    clusters, cur = [], [lows[0]]
    for p in lows[1:]:
        if p[0] - cur[0][0] <= CLUSTER_ATR * atr:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)
    best = None
    for cl in clusters:
        level = float(np.mean([v for v, _ in cl]))
        last = max(i for _, i in cl)
        if level > c[-1] or (c[last + 1:] < level - BROKEN_ATR * atr).any():
            continue
        if best is None or level > best[0]:
            best = (level, len(cl))
    return best


def breakout_support(h: np.ndarray, c: np.ndarray, atr: float) -> float | None:
    """The most recent old swing high that price broke above, ran away from and came back to."""
    n = len(c)
    for i in reversed(pivots(h, PIVOT_WEEKS, low=False)):
        level = h[i]
        if level > c[-1]:
            continue
        above = np.nonzero(c[i + 1:] > level)[0]
        if not len(above):
            continue
        brk = i + 1 + above[0]
        if brk < n - BREAKOUT_LOOKBACK or brk >= n - 1:
            continue
        if h[brk:].max() - level >= AWAY_ATR * atr:
            return float(level)
    return None


def find_support(universe: pd.DataFrame, bars: dict[str, pd.DataFrame],
                 now: datetime | None = None) -> tuple[pd.DataFrame, int]:
    """Stocks at support on the latest weekly bar, and how many stocks were checked."""
    now = now or datetime.now(timezone.utc)
    out, checked = [], 0
    for row in universe.to_dict("records"):
        df = vstop.weekly_frame(row, bars, now)
        if df is None or len(df) < vstop.VSTOP_LENGTH + 10:
            continue
        checked += 1
        h, l, c = (df[k].to_numpy(float) for k in ("High", "Low", "Close"))
        atr = row.get("ATR|1W")
        if not atr or not np.isfinite(atr):
            atr = vstop.wilder_atr(h, l, c)
        if not np.isfinite(atr) or atr <= 0:
            continue
        top = h[-PULLBACK_WEEKS:].max()
        if top - c[-1] < PULLBACK_ATR * atr:
            continue

        levels: dict[str, float] = {}
        touches = None
        sw = swing_support(h, l, c, atr)
        if sw:
            levels["sw"], touches = sw
        br = breakout_support(h, c, atr)
        if br is not None:
            levels["br"] = br
        ma_name = None
        for name, now_k, prev_k in (("50D", "SMA50", "SMA50[1]"), ("200D", "SMA200", "SMA200[1]")):
            ma, prev = row.get(now_k), row.get(prev_k)
            if ma and prev and ma > prev and at_level(ma, c[-1], l[-1], atr)[0]:
                if "ma" not in levels or ma > levels["ma"]:
                    levels["ma"], ma_name = float(ma), name
        stop, up = vstop.volatility_stop(h, l, c)
        if up[-1]:
            levels["vs"] = float(stop[-1])

        hits = {}
        for kind, level in levels.items():
            ok, held, dist = at_level(level, c[-1], l[-1], atr)
            if ok:
                hits[kind] = (level, dist, held)
        if not hits:
            continue
        nearest = min(hits, key=lambda k: hits[k][1])
        atr_gap, matches_tv = vstop.atr_check(df, row)
        rec = {
            **row,
            "last_close": c[-1],
            "level": hits[nearest][0],
            "dist_atr": hits[nearest][1],
            "held": any(v[2] for v in hits.values()),
            "confluence": len(hits),
            "touches": touches if "sw" in hits else None,
            "ma_name": ma_name if "ma" in hits else None,
            "pullback_pct": (c[-1] / top - 1) * 100,
            "atr_gap": atr_gap,
            "matches_tv": matches_tv,
        }
        for kind in KINDS:
            rec[f"lvl_{kind}"] = hits[kind][0] if kind in hits else None
            rec[f"dist_{kind}"] = hits[kind][1] if kind in hits else None
        out.append(rec)
    return pd.DataFrame(out), checked


def run(universe: pd.DataFrame, bars: dict[str, pd.DataFrame], info: dict) -> tuple[pd.DataFrame, dict]:
    rows, checked = find_support(universe, bars)
    counts = {k: int(rows[f"lvl_{k}"].notna().sum()) if len(rows) else 0 for k in KINDS}
    meta = {**info, "checked": checked, "at_support": len(rows), "counts": counts,
            "near_atr": NEAR_ATR, "pullback_atr": PULLBACK_ATR, "pullback_weeks": PULLBACK_WEEKS}
    share = len(rows) / checked * 100 if checked else 0
    print(f"Support: {len(rows)} of {checked} stocks at support ({share:.1f}%); by kind {counts}", file=sys.stderr)
    return rows, meta
