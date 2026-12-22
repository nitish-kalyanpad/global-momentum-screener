"""Stocks that have pulled back to a support level.

Four kinds of support, on weekly bars:

- Swing low: a weekly low with higher lows for PIVOT_WEEKS weeks either side, from the last
  SWING_LOOKBACK weeks. Lows within CLUSTER_ATR of each other are one level, and the number of
  lows in it is its touches. The level must not have been broken: no weekly close more than
  BROKEN_ATR below it since its last touch.
- Breakout retest: a weekly swing high that price later closed above (within the last
  BREAKOUT_LOOKBACK weeks) and then moved at least AWAY_ATR beyond, and has now come back to.
- Moving average: the 50-day or 200-day simple moving average (TradingView's), while it is rising.
  For past weeks, where only weekly bars exist, the 10-week and 40-week averages stand in.
- VStop: TradingView's weekly Volatility Stop (20, 2x) while it points up, as on the VStop page.

A stock is at a level when the weekly close is at or above it and either within NEAR_ATR of it,
or the week's low reached it and the close is within HELD_MAX_ATR (it was tested and held). It
must also have pulled back: at least PULLBACK_ATR below its highest high of the last
PULLBACK_WEEKS weeks. Distances are in weekly ATR(14), so they mean the same for quiet and
volatile stocks.
"""
from __future__ import annotations

import numpy as np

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
KIND_BIT = {k: 1 << i for i, k in enumerate(KINDS)}


def pivots(values: np.ndarray, k: int, low: bool) -> np.ndarray:
    """Bars with k bars either side that are all higher (low=True) or lower (low=False)."""
    if len(values) < 2 * k + 1:
        return np.array([], int)
    win = np.lib.stride_tricks.sliding_window_view(values, 2 * k + 1)
    mid = win[:, k]
    side = np.delete(win, k, axis=1)
    with np.errstate(invalid="ignore"):
        hit = mid < side.min(axis=1) if low else mid > side.max(axis=1)
    hit &= ~np.isnan(win).any(axis=1)
    return np.nonzero(hit)[0] + k


def at_level(level: float, close: float, week_low: float, atr: float) -> tuple[bool, bool, float]:
    """Whether the week is at this level, whether it tested and held it, and the distance from
    the close down to the level in ATRs."""
    if not np.isfinite(level) or close < level:
        return False, False, float("nan")
    dist = (close - level) / atr
    held = week_low <= level
    return dist <= NEAR_ATR or (held and dist <= HELD_MAX_ATR), held, dist


def swing_support(l: np.ndarray, c: np.ndarray, atr: float, lows: np.ndarray) -> tuple[float, int] | None:
    """The nearest unbroken swing-low level at or below the close, and its touches. `l` and `c`
    end at the week being checked; `lows` are swing lows confirmed by then."""
    lows = lows[lows >= len(c) - SWING_LOOKBACK]
    if not len(lows):
        return None
    order = lows[np.argsort(l[lows])]
    vals = l[order]
    best = None
    start = 0
    for j in range(1, len(order) + 1):
        if j < len(order) and vals[j] - vals[start] <= CLUSTER_ATR * atr:
            continue
        level = float(vals[start:j].mean())
        last = int(order[start:j].max())
        if level <= c[-1] and not (c[last + 1:] < level - BROKEN_ATR * atr).any():
            if best is None or level > best[0]:
                best = (level, j - start)
        start = j
    return best


def breakout_support(h: np.ndarray, c: np.ndarray, atr: float, highs: np.ndarray) -> float | None:
    """The most recent old swing high that price broke above, ran away from and came back to."""
    n = len(c)
    for i in highs[::-1]:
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


def support_at(h: np.ndarray, l: np.ndarray, c: np.ndarray, t: int, atr: float,
               lows: np.ndarray, highs: np.ndarray, mas: list[tuple[str, float]], vstop_level: float) -> dict | None:
    """Support found at week t (bars up to and including t), or None.

    `lows`/`highs` are swing points on the whole series; only those confirmed by week t are used.
    `mas` are the rising moving averages at week t, as (name, level). `vstop_level` is the stop at
    week t if it points up, else NaN.
    """
    if not np.isfinite(atr) or atr <= 0:
        return None
    h, l, c = h[:t + 1], l[:t + 1], c[:t + 1]
    if h[-PULLBACK_WEEKS:].max() - c[-1] < PULLBACK_ATR * atr:
        return None
    confirmed = t - PIVOT_WEEKS
    levels: dict[str, float] = {}
    touches = ma_name = None
    sw = swing_support(l, c, atr, lows[lows <= confirmed])
    if sw:
        levels["sw"], touches = sw
    br = breakout_support(h, c, atr, highs[highs <= confirmed])
    if br is not None:
        levels["br"] = br
    for name, ma in mas:
        if at_level(ma, c[-1], l[-1], atr)[0] and ("ma" not in levels or ma > levels["ma"]):
            levels["ma"], ma_name = float(ma), name
    if np.isfinite(vstop_level):
        levels["vs"] = float(vstop_level)

    hits = {}
    for kind, level in levels.items():
        ok, held, dist = at_level(level, c[-1], l[-1], atr)
        if ok:
            hits[kind] = (level, dist, held)
    if not hits:
        return None
    nearest = min(hits, key=lambda k: hits[k][1])
    return {
        "hits": hits,
        "level": hits[nearest][0],
        "dist_atr": hits[nearest][1],
        "held": any(v[2] for v in hits.values()),
        "confluence": len(hits),
        "touches": touches if "sw" in hits else None,
        "ma_name": ma_name if "ma" in hits else None,
        "pullback_pct": (c[-1] / h[-PULLBACK_WEEKS:].max() - 1) * 100,
        "mask": sum(KIND_BIT[k] for k in hits),
    }


def kinds_label(s: dict) -> str:
    """'Swing low ×2 · 200D · VStop'"""
    names = []
    for k in KINDS:
        if k not in s["hits"]:
            continue
        if k == "sw":
            names.append(f"Swing low ×{s['touches']}" if s["touches"] else "Swing low")
        elif k == "br":
            names.append("Breakout retest")
        elif k == "ma":
            names.append(s["ma_name"] or "MA")
        else:
            names.append("VStop")
    return " · ".join(names)
