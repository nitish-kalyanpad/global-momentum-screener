"""Fresh breakouts: stocks whose weekly close has just come out of a chart pattern.

Four kinds, on weekly bars:

- Cup with handle: after a rise, a rounded pullback that recovers to near its old high (the cup),
  then a short, shallow dip (the handle). The breakout is a close above the handle's high.
- Range: price moving sideways between a roughly flat top and bottom.
- Channel: the same between two parallel sloping lines. Falling channels only, plus rising ones
  whose top is broken, which means the climb is speeding up.
- Triangle: the two lines close in on each other (ascending, symmetrical or a falling wedge).

For the last three, a line is drawn along the swing highs and another along the swing lows of the
weeks before the breakout. Each line needs at least MIN_TOUCHES swing points close to it, and
price has to have swung between them several times without straying outside. The breakout is the first weekly close clearly above
the top line, and a stock is listed only while its latest close is still above that point.

Distances are in weekly ATR(14), so they mean the same for quiet and volatile stocks. Pattern
reading is partly judgement: these are fixed rules, and a person may draw some lines differently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RECENT_WEEKS = 3         # breakouts within this many weekly bars are listed, the latest included
LOOKBACK = 60            # longest pattern, in weeks
CLEAR_ATR = 0.1          # the breakout close must be this far above the line

# ranges, channels and triangles
WINDOWS = (52, 44, 37, 31, 26, 22, 18, 15, 12)  # pattern lengths tried, longest first
PIVOT = 2                # a swing high or low has this many lower highs or higher lows either side
MIN_TOUCHES = 2          # swing points on each line...
MIN_TOUCHES_TOTAL = 5    # ...and on both together
TOUCH_ATR = 0.4          # this close to a line counts as touching it
STRAY_ATR = 0.5          # no week's high or low may be further than this outside the lines
SPAN = 0.5               # each line's touches must cover at least this share of the pattern
STARTS_BY = 0.3          # both lines are touched for the first time within this share of it
MIN_SWINGS = 3           # times price goes from touching one line to touching the other
HEIGHT_ATR = (2.0, 9.0)  # distance between the lines, on average over the pattern
MAX_DEPTH = 0.45         # ...and as a share of the price
FLAT = 0.35              # the lines' drift over the pattern, as a share of its height, that is still a range
NARROWING = 0.55         # a triangle ends at most this share of the height it started with
WIDENING = 1.5           # beyond this the lines spread apart, which is none of the patterns

# cup with handle
CUP_WEEKS = (8, 50)
CUP_DEPTH = (0.12, 0.45)
CUP_MIN_ATR = 2.5
LIP_MATCH = (0.90, 1.06)     # the handle's high as a share of the cup's old high
BOTTOM_AT = (0.2, 0.8)       # where in the cup the low falls: neither a sudden drop nor a late one
ROUND_SHARE = 0.3            # share of the cup's weeks spent in its lower third; a V has few
HANDLE_WEEKS = (2, 10)
HANDLE_MAX_DEPTH = 0.5       # of the cup's depth
HANDLE_MIN_ATR = 0.5
PRIOR_RISE = 1.25            # the old high against the low of the PRIOR_WEEKS before it
PRIOR_WEEKS = 40

KINDS = {"ch": "Cup with handle", "rg": "Range", "cn": "Channel", "tr": "Triangle"}


def _pivots(v: np.ndarray, high: bool) -> np.ndarray:
    """Swing points of a short array: bars at least as extreme as PIVOT bars either side."""
    if len(v) < 2 * PIVOT + 1:
        return np.array([], int)
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * PIVOT + 1)
    return np.flatnonzero(win[:, PIVOT] == (win.max(axis=1) if high else win.min(axis=1))) + PIVOT


def _line(v: np.ndarray, piv: np.ndarray, atr: float, upper: bool) -> tuple[float, float, np.ndarray] | None:
    """The line through two swing points that touches the most of them without the weeks straying
    outside it: (slope, value at week 0, the swing points it touches)."""
    if len(piv) < MIN_TOUCHES:
        return None
    i, j = np.triu_indices(len(piv), 1)
    a, b = piv[i], piv[j]
    wide = b - a >= 3
    a, b = a[wide], b[wide]
    if not len(a):
        return None
    slope = (v[b] - v[a]) / (b - a)
    base = v[a] - slope * a
    lines = base[:, None] + slope[:, None] * np.arange(len(v))[None, :]
    out = (v[None, :] - lines) * (1 if upper else -1)
    stray = out.max(axis=1)
    touch = np.abs(out[:, piv]) <= TOUCH_ATR * atr
    n = touch.sum(axis=1)
    span = np.array([np.ptp(piv[t]) for t in touch]) / len(v)
    ok = (stray <= STRAY_ATR * atr) & (n >= MIN_TOUCHES) & (span >= SPAN)
    if not ok.any():
        return None
    best = int(np.argmax(np.where(ok, n + span - stray / atr, -np.inf)))
    return float(slope[best]), float(base[best]), piv[touch[best]]


def _swings(top: np.ndarray, low: np.ndarray) -> int:
    """How many times price goes from touching one line to touching the other."""
    order = sorted([(i, 1) for i in top] + [(i, 0) for i in low])
    return sum(a[1] != b[1] for a, b in zip(order, order[1:]))


def _between_lines(h, l, c, atr: float, b: int) -> dict | None:
    """A range, channel or triangle over the weeks before b that week b's close comes out of."""
    for w in WINDOWS:
        s = b - w
        if s < 0:
            continue
        hw, lw, cw = h[s:b], l[s:b], c[s:b]
        # the close must be near the top of the window for any line along its highs to be crossed
        top = _line(hw, _pivots(hw, True), atr, True)
        if top is None:
            continue
        at_b = top[1] + top[0] * w
        x = np.arange(w)
        if c[b] <= at_b + CLEAR_ATR * atr or (cw > top[1] + top[0] * x + CLEAR_ATR * atr).any():
            continue
        low = _line(lw, _pivots(lw, False), atr, False)
        if low is None or len(top[2]) + len(low[2]) < MIN_TOUCHES_TOTAL:
            continue
        if max(top[2][0], low[2][0]) > STARTS_BY * w or _swings(top[2], low[2]) < MIN_SWINGS:
            continue
        h0, h1 = top[1] - low[1], at_b - (low[1] + low[0] * w)
        height = (h0 + h1) / 2
        if h0 <= 0 or h1 <= 0 or not HEIGHT_ATR[0] * atr <= height <= HEIGHT_ATR[1] * atr:
            continue
        if height / (top[1] + top[0] * w / 2) > MAX_DEPTH or h1 / h0 > WIDENING:
            continue
        drift_top, drift_low = top[0] * w / height, low[0] * w / height
        drift = (drift_top + drift_low) / 2
        if h1 / h0 <= NARROWING:
            if drift_top > FLAT:
                continue  # a rising wedge, which more often breaks down
            kind = "tr"
            name = ("Ascending triangle" if drift_top > -FLAT and drift_low > FLAT
                    else "Falling wedge" if drift_low < 0 else "Triangle")
        elif max(abs(drift_top), abs(drift_low)) <= FLAT:
            kind, name = "rg", "Range"
        elif abs(drift) <= FLAT or drift_top * drift_low <= 0:
            continue  # neither flat, parallel nor closing in
        else:
            kind, name = "cn", "Falling channel" if drift < 0 else "Rising channel"
        return {
            "kind": kind, "name": name, "weeks": w, "pivot": float(at_b), "depth": height / (top[1] + top[0] * w / 2),
            "touches": int(len(top[2]) + len(low[2])), "low": float(lw.min()),
            "lines": [[s, top[1], b, at_b], [s, low[1], b, low[1] + low[0] * w]],
        }
    return None


def _cup(h, l, c, atr: float, b: int) -> dict | None:
    """A cup with handle whose handle week b's close comes out of."""
    lo_i = max(0, b - LOOKBACK)
    tail = h[max(lo_i, b - HANDLE_WEEKS[1]):b]
    if len(tail) < HANDLE_WEEKS[0]:
        return None
    r = b - len(tail) + int(np.argmax(tail))      # the cup's right lip, where the handle starts
    if b - r < HANDLE_WEEKS[0]:
        return None
    pivot = h[r]
    if c[b] <= pivot + CLEAR_ATR * atr:
        return None
    first, last = max(lo_i, r - CUP_WEEKS[1]), r - CUP_WEEKS[0]
    if last < first:
        return None
    # the left lip: the highest high before the cup. Must not be beaten between the lips.
    p = first + int(np.argmax(h[first:last + 1]))
    if not LIP_MATCH[0] <= pivot / h[p] <= LIP_MATCH[1] or h[p + 1:r].max() > max(h[p], pivot):
        return None
    k = p + 1 + int(np.argmin(l[p + 1:r]))
    rim, bottom, weeks = min(h[p], pivot), l[k], r - p
    height = rim - bottom
    if not CUP_DEPTH[0] <= height / rim <= CUP_DEPTH[1] or height < CUP_MIN_ATR * atr:
        return None
    if not BOTTOM_AT[0] <= (k - p) / weeks <= BOTTOM_AT[1]:
        return None
    if (l[p + 1:r] <= bottom + height / 3).mean() < ROUND_SHARE:
        return None
    dip = pivot - l[r + 1:b].min()
    if not HANDLE_MIN_ATR * atr <= dip <= HANDLE_MAX_DEPTH * height or b - r > weeks / 2:
        return None
    before = l[max(0, p - PRIOR_WEEKS):p]
    if len(before) < 8 or h[p] < PRIOR_RISE * before.min():
        return None
    return {
        "kind": "ch", "name": KINDS["ch"], "weeks": b - p, "pivot": float(pivot), "depth": height / rim,
        "touches": None, "low": float(bottom),
        "lines": [[r, float(pivot), b, float(pivot)]],
        "cup": [p, float(h[p]), k, float(bottom), r, float(pivot)],
    }


def breakout_at(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray, b: int) -> dict | None:
    """The pattern week b's close breaks out of, or None. Only weeks up to b are used."""
    if b < WINDOWS[-1] + 1 or not c[b] > c[max(0, b - 4):b].max():
        return None
    a = atr[b - 1]
    if not np.isfinite(a) or a <= 0:
        return None
    return _cup(h, l, c, a, b) or _between_lines(h, l, c, a, b)


def breakout_record(idx: pd.DatetimeIndex, h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray,
                    complete: int) -> dict | None:
    """The latest breakout of the last RECENT_WEEKS bars that is still holding."""
    n = len(c)
    for b in range(n - 1, max(0, n - 1 - RECENT_WEEKS), -1):
        p = breakout_at(h, l, c, atr, b)
        if p and c[-1] > p["pivot"]:
            return {
                **{k: v for k, v in p.items() if k not in ("name", "lines", "cup")},
                "pattern": p["name"],
                "week": idx[b].strftime("%Y-%m-%d"),
                "weeks_ago": n - 1 - b,
                "live": b >= complete,       # the breakout week isn't over, so its close can still change
                "above": (c[-1] / p["pivot"] - 1) * 100,
                # for the chart: the pattern's lines as [weeks before the latest bar, price] points
                "draw": [[[n - 1 - i, float(v)] for i, v in zip(s[0::2], s[1::2])]
                         for s in ([p["cup"]] if "cup" in p else []) + p["lines"]],
                "depth": p["depth"] * 100,
                "last_close": float(c[-1]),
            }
    return None
