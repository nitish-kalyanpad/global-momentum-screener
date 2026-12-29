"""Every weekly signal, in one pass over the stock universe.

For each stock with weekly history (history.py) this computes the VStop (vstop.py), the
relative strength against the S&P 500 (rs.py) and support (support.py), now and for past weeks.
From those it builds:

- the rows of the VStop, RS and support pages;
- the same three signals per ticker, for the columns and filters every page shares;
- the share of stocks with RS above zero, with the VStop up, and at support, week by week
  (support for past weeks is saved with the history, as it is the slow one);
- a track record: how stocks did 4, 8 and 13 weeks after each signal, against all stocks in
  the same weeks;
- the last year of weekly closes per stock, for the mini charts.

Survivorship: the universe is today's stocks of at least WEEKLY_MIN_MARKET_CAP, so the track
record leaves out companies that shrank below it or disappeared.
"""
from __future__ import annotations

import sys
import time
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import breakouts as bo
import highs as hi
import history
import rs as rsmod
import support as sp
import vstop

WEEKLY_MIN_MARKET_CAP = 1e9   # USD; about 7,000 stocks worldwide
HISTORY_WEEKS = 156           # weeks of market-wide history and track record (3 years)
HORIZONS = (4, 8, 13)         # weeks after a signal
SPARK_WEEKS = 52              # weekly closes in each mini chart
CHART_WEEKS = 52              # weekly bars in each chart of the Charts view
SPARK_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"  # 64 levels
MIN_BARS = vstop.VSTOP_LENGTH + 10
SIGNALS = {  # track record rows, in page order
    "vstop": "Weekly VStop turned up",
    "rs_cross": "RS vs SPX crossed above 0",
    "support": "Reached support (any kind)",
    "support_sw": "Reached a swing low",
    "support_br": "Reached a breakout retest",
    "support_ma": "Reached a rising 10/40-week average",
    "support_vs": "Reached the rising VStop",
    "support_rs": "Reached support with RS above 0",
    "ath": "Broke a high from 2+ years ago",
    "ath5": "Broke a high from 5+ years ago",
    "bo": "Broke out of any pattern",
    "bo_rg": "Broke out of a range",
    "bo_ch": "Broke out of a cup with handle",
    "bo_cn": "Broke out of a channel",
    "bo_tr": "Broke out of a triangle",
    "bo_rs": "Broke out with RS above 0",
}


def spark(close: np.ndarray) -> tuple[str, float, float]:
    """The last SPARK_WEEKS closes as one character each (0-63 between their low and high)."""
    w = close[-SPARK_WEEKS:]
    w = w[np.isfinite(w)]
    if len(w) < 2:
        return "", float("nan"), float("nan")
    lo, hi = float(w.min()), float(w.max())
    span = hi - lo or 1.0
    return "".join(SPARK_CHARS[int(round((v - lo) / span * 63))] for v in w), lo, hi


def chart(h: np.ndarray, l: np.ndarray, c: np.ndarray, stop: np.ndarray) -> list:
    """The last CHART_WEEKS weekly bars for the Charts view: [low, span, bars]. Each week in `bars`
    is high, low and close as three characters each (0 is the window's low, 262143 its high), then
    the VStop as two characters (1365 is the low and 2730 the high, so a stop up to a whole range
    outside the prices still fits)."""
    h, l, c, stop = (a[-CHART_WEEKS:] for a in (h, l, c, stop))
    lo, hi = float(np.nanmin(l)), float(np.nanmax(h))
    span = hi - lo or abs(hi) or 1.0
    hlc = np.stack([h, l, c], axis=1)
    q3 = np.clip(np.round((np.nan_to_num(hlc, nan=c[-1]) - lo) / span * 262143), 0, 262143).astype(int)
    q2 = np.clip(np.round((np.nan_to_num(stop, nan=c[-1]) - lo) / span * 1365) + 1365, 0, 4095).astype(int)
    ch = SPARK_CHARS
    bars = "".join(
        "".join(ch[v >> 12] + ch[(v >> 6) & 63] + ch[v & 63] for v in row) + ch[s >> 6] + ch[s & 63]
        for row, s in zip(q3, q2)
    )
    return [lo, span, bars]


def history_weeks(now: datetime) -> list[pd.Timestamp]:
    """The last HISTORY_WEEKS completed weeks, oldest first."""
    last = history.monday(now)
    if not history.week_is_complete(last, now):
        last -= pd.Timedelta(weeks=1)
    return [last - pd.Timedelta(weeks=i) for i in range(HISTORY_WEEKS - 1, -1, -1)]


def run(scan_url: str, stock_types: dict, min_market_cap: float = WEEKLY_MIN_MARKET_CAP,
        cache_path: Path = history.CACHE_PATH, refresh: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    universe = history.fetch_universe(scan_url, stock_types, min_market_cap)
    mapped = int(universe["candidates"].notna().sum())
    print(f"Weekly: {len(universe)} stocks >= ${min_market_cap:,.0f}, {mapped} possibly on Yahoo", file=sys.stderr)
    cache = history.load_cache(cache_path)
    bench = history.benchmark_row(scan_url, rsmod.RS_BENCHMARK, rsmod.RS_BENCHMARK_YAHOO)
    rows = universe.to_dict("records")
    frames, load_stats = history.load_frames([bench, *rows], cache, now, refresh)
    spx_df = frames.pop(rsmod.RS_BENCHMARK, None)
    spx = spx_df["Close"] if spx_df is not None and len(spx_df) > rsmod.RS_PERIOD else None
    if spx is None:
        print("  warning: no S&P 500 history, so RS is left out", file=sys.stderr)

    t0 = time.monotonic()
    weeks = history_weeks(now)
    week_set = set(weeks)
    # past support covers the stocks of its time, so start it again when the universe rule changes
    rule = f"{history.VOLUME_FIELD}>{history.MIN_VOLUME}"
    if cache.get("support_rule") != rule:
        cache["support"], cache["support_rule"] = {}, rule
    saved_support = cache.setdefault("support", {})
    todo_weeks = [w for w in weeks if w not in saved_support]
    new_support = {w: {"checked": 0, "at": {}} for w in todo_weeks}

    # past breakouts too, and again when their rules change
    bo_rule = f"{rule} {zlib.crc32(Path(bo.__file__).read_bytes())}"
    if cache.get("breakout_rule") != bo_rule:
        cache["breakouts"], cache["breakout_rule"] = {}, bo_rule
    saved_bo = cache.setdefault("breakouts", {})
    todo_bo = [w for w in weeks if w not in saved_bo]
    new_bo = {w: {"checked": 0, "at": {}} for w in todo_bo}

    flips, rs_rows, sup_rows, high_rows, bo_rows = [], [], [], [], []
    breaks_now = 0
    signals: dict[str, dict] = {}
    sparks: dict[str, tuple] = {}
    charts: dict[str, list] = {}
    breadth = defaultdict(lambda: [0, 0, 0, 0])   # week -> [stocks, RS > 0, VStop up, multi-year high broken]
    base = defaultdict(list)                      # (week, h) -> every stock's return
    events: list[tuple[str, pd.Timestamp, int, float]] = []
    kept: dict[str, tuple] = {}                   # ticker -> (index, closes, rs) for support events
    checked = 0

    for row in rows:
        t = row["ticker"]
        df = frames.get(t)
        if df is None or len(df) < MIN_BARS:
            continue
        checked += 1
        idx = df.index
        h, l, c = (df[k].to_numpy(float) for k in ("High", "Low", "Close"))
        n = len(c)
        complete = n if history.week_is_complete(idx[-1], now) else n - 1  # bars [0, complete) are done
        stop, up = vstop.volatility_stop(h, l, c)
        atr = vstop.wilder_atr_series(h, l, c)
        atr_gap, matches_tv = vstop.atr_check(atr[-1], row)
        quality = {"atr_gap": atr_gap, "matches_tv": matches_tv}
        rs = rsmod.rs_series(df["Close"], spx) if spx is not None else np.full(n, np.nan)

        flip = vstop.flip_record(df, stop, up, now)
        if flip:
            flips.append({**row, **flip, **quality})
        rsrec = rsmod.rs_record(df["Close"], rs) if spx is not None else None
        if rsrec and rsrec["rs"] > 0:
            rs_rows.append({**row, **rsrec, "live": not history.week_is_complete(idx[-1], now), **quality})

        # support now, with TradingView's ATR and daily moving averages
        lows, highs = sp.pivots(l, sp.PIVOT_WEEKS, True), sp.pivots(h, sp.PIVOT_WEEKS, False)
        tv_atr = row.get("ATR|1W")
        atr_now = tv_atr if tv_atr and np.isfinite(tv_atr) else atr[-1]
        mas = [(name, row[k]) for name, k, k1 in (("50D", "SMA50", "SMA50[1]"), ("200D", "SMA200", "SMA200[1]"))
               if row.get(k) and row.get(k1) and row[k] > row[k1]]
        now_sup = sp.support_at(h, l, c, n - 1, atr_now, lows, highs, mas, stop[-1] if up[-1] else np.nan)
        if now_sup:
            sup_rows.append({**row, **{k: v for k, v in now_sup.items() if k != "hits"},
                             "kinds": sp.kinds_label(now_sup), "last_close": c[-1],
                             **{f"lvl_{k}": now_sup["hits"][k][0] if k in now_sup["hits"] else None for k in sp.KINDS},
                             **{f"dist_{k}": now_sup["hits"][k][1] if k in now_sup["hits"] else None for k in sp.KINDS},
                             **quality})

        # a new high after years
        brk, prev_at = hi.old_high_breaks(h)
        breaks_now += bool(brk[-1])
        high = hi.high_record(idx, h, l, c, brk, prev_at, complete)
        if high:
            high_rows.append({**row, **high, **quality})

        # out of a range, cup with handle, channel or triangle
        out = bo.breakout_record(idx, h, l, c, atr, complete)
        if out:
            v10, v90 = row.get(history.VOLUME_FIELD), row.get("average_volume_90d_calc")
            bo_rows.append({**row, **out, "vol_ratio": v10 / v90 if v10 and v90 else None, **quality})

        signals[t] = {
            "rs": float(rs[-1]) if np.isfinite(rs[-1]) else None,
            "vu": bool(up[-1]),
            "sk": sp.kinds_label(now_sup) if now_sup else None,
            "cf": now_sup["confluence"] if now_sup else 0,
            "vst": float(stop[-1]),
            "sl": now_sup["level"] if now_sup else None,
            "nh": round(high["years"], 1) if high else None,
            "nho": bool(high["open_ended"]) if high else None,
            "bk": out["pattern"] if out else None,
            "bkw": out["weeks_ago"] if out else None,
        }
        sparks[t] = spark(c)
        charts[t] = chart(h, l, c, stop) + [idx[-1].strftime("%Y-%m-%d")]

        # past weeks: breadth, the track record, and support where not saved yet
        pos = {w: i for i, w in enumerate(idx[:complete]) if w in week_set}
        if not pos:
            continue
        fwd = {hz: np.full(n, np.nan) for hz in HORIZONS}
        for hz in HORIZONS:
            if complete > hz:
                fwd[hz][:complete - hz] = c[hz:complete] / c[:complete - hz] - 1
        for w, i in pos.items():
            b = breadth[w]
            b[0] += 1
            b[1] += bool(np.isfinite(rs[i]) and rs[i] > 0)
            b[2] += bool(up[i])
            b[3] += bool(brk[i])
            for hz in HORIZONS:
                r = fwd[hz][i]
                if np.isfinite(r):
                    base[(w, hz)].append(r)
                    if i > 0 and up[i] and not up[i - 1]:
                        events.append(("vstop", w, hz, r))
                    if i > 0 and np.isfinite(rs[i]) and rs[i] > 0 and np.isfinite(rs[i - 1]) and rs[i - 1] <= 0:
                        events.append(("rs_cross", w, hz, r))
                    if brk[i]:
                        events.append(("ath", w, hz, r))
                        if i - prev_at[i] >= 5 * hi.WEEKS_PER_YEAR:
                            events.append(("ath5", w, hz, r))
        if todo_weeks:
            sma10 = df["Close"].rolling(10).mean().to_numpy(float)
            sma40 = df["Close"].rolling(40).mean().to_numpy(float)
            for w in todo_weeks:
                i = pos.get(w)
                if i is None or i < MIN_BARS:
                    continue
                new_support[w]["checked"] += 1
                past_mas = [(name, ma[i]) for name, ma in (("10W", sma10), ("40W", sma40))
                            if np.isfinite(ma[i]) and np.isfinite(ma[i - 1]) and ma[i] > ma[i - 1]]
                s = sp.support_at(h, l, c, i, atr[i], lows, highs, past_mas, stop[i] if up[i] else np.nan)
                if s:
                    new_support[w]["at"][t] = s["mask"]
        for w in todo_bo:
            i = pos.get(w)
            if i is None or i < MIN_BARS:
                continue
            new_bo[w]["checked"] += 1
            p = bo.breakout_at(h, l, c, atr, i)
            if p:
                new_bo[w]["at"][t] = p["kind"]
        kept[t] = (pos, fwd, rs)

    saved_support.update(new_support)
    saved_bo.update(new_bo)
    for saved in (saved_support, saved_bo):
        for w in [w for w in saved if w < weeks[0]]:
            del saved[w]
    print(f"  signals: {checked} stocks in {time.monotonic() - t0:.0f}s "
          f"(support worked out for {len(todo_weeks)} past weeks, breakouts for {len(todo_bo)})", file=sys.stderr)

    # support events: the first week of each stretch at support
    for i_w, w in enumerate(weeks):
        prev = saved_support.get(weeks[i_w - 1], {}).get("at", {}) if i_w else {}
        for t, mask in saved_support.get(w, {}).get("at", {}).items():
            if t not in kept:
                continue
            pos, fwd, rs = kept[t]
            i = pos.get(w)
            if i is None:
                continue
            entered = mask & ~prev.get(t, 0)
            if not entered:
                continue
            for hz in HORIZONS:
                r = fwd[hz][i]
                if not np.isfinite(r):
                    continue
                events.append(("support", w, hz, r))
                for k in sp.KINDS:
                    if entered & sp.KIND_BIT[k]:
                        events.append((f"support_{k}", w, hz, r))
                if np.isfinite(rs[i]) and rs[i] > 0:
                    events.append(("support_rs", w, hz, r))

    # breakout events: a further one within RECENT_WEEKS of the last is the same move
    last_bo: dict[str, int] = {}
    for i_w, w in enumerate(weeks):
        for t, kind in saved_bo.get(w, {}).get("at", {}).items():
            again = i_w - last_bo.get(t, -99) <= bo.RECENT_WEEKS
            last_bo[t] = i_w
            if again or t not in kept or w not in kept[t][0]:
                continue
            pos, fwd, rs = kept[t]
            i = pos[w]
            for hz in HORIZONS:
                r = fwd[hz][i]
                if np.isfinite(r):
                    events += [("bo", w, hz, r), (f"bo_{kind}", w, hz, r)]
                    if np.isfinite(rs[i]) and rs[i] > 0:
                        events.append(("bo_rs", w, hz, r))

    track = track_record(events, base)
    series = []
    for w in weeks:
        b = breadth.get(w)
        s, o = saved_support.get(w), saved_bo.get(w)
        if not b or not b[0]:
            continue
        series.append({
            "w": w.strftime("%Y-%m-%d"),
            "rs": b[1] / b[0] * 100,
            "vu": b[2] / b[0] * 100,
            "sp": len(s["at"]) / s["checked"] * 100 if s and s["checked"] else None,
            "nh": b[3] / b[0] * 100,
            "bo": len(o["at"]) / o["checked"] * 100 if o and o["checked"] else None,
        })
    now_point = None
    if checked:
        now_point = {
            "w": history.monday(now).strftime("%Y-%m-%d"),
            "rs": sum(1 for v in signals.values() if v["rs"] is not None and v["rs"] > 0) / checked * 100,
            "vu": sum(v["vu"] for v in signals.values()) / checked * 100,
            "sp": len(sup_rows) / checked * 100,
            "nh": breaks_now / checked * 100,
            "bo": sum(r["weeks_ago"] == 0 for r in bo_rows) / checked * 100,
        }

    history.save_cache(cache, cache_path)
    info = {
        "universe": len(universe),
        "checked": checked,
        "min_market_cap": min_market_cap,
        "spx_50w": float((spx.iloc[-1] / spx.iloc[-1 - rsmod.RS_PERIOD] - 1) * 100) if spx is not None else None,
        # stocks per industry and sector in the whole universe, so a page can show what share of
        # an industry is in its list
        "groups": {k: {str(n): int(v) for n, v in universe[col].value_counts().items()}
                   for k, col in (("in", "industry"), ("se", "sector"))},
        **load_stats,
    }
    flips_df, rs_df, sup_df = pd.DataFrame(flips), pd.DataFrame(rs_rows), pd.DataFrame(sup_rows)
    print(f"VStop: {int((flips_df.get('week') == 'done').sum()) if len(flips_df) else 0} turned up last week, "
          f"{int((flips_df.get('week') == 'live').sum()) if len(flips_df) else 0} this week so far · "
          f"RS: {len(rs_df)} above 0 · Support: {len(sup_df)} · Breakouts: {len(bo_rows)} of {checked}", file=sys.stderr)
    return {
        "flips": flips_df, "rs": rs_df, "support": sup_df, "highs": pd.DataFrame(high_rows),
        "breakouts": pd.DataFrame(bo_rows), "signals": signals, "sparks": sparks, "charts": charts,
        "breadth": {"weeks": series, "now": now_point}, "track": track, "info": info,
    }


def track_record(events: list[tuple[str, pd.Timestamp, int, float]], base: dict) -> dict:
    """Per signal and horizon: how many cases, the median return and how often it was positive,
    next to all stocks in the same weeks (each case is paired with its own week's median and
    share positive). Medians, because a few huge rebounds would swamp an average."""
    week_stats = {k: (float(np.median(v)), float(np.mean(np.array(v) > 0))) for k, v in base.items() if v}
    acc = defaultdict(lambda: ([], [], []))  # returns, week medians, week shares positive
    for kind, w, hz, r in events:
        ws = week_stats.get((w, hz))
        if ws is None:
            continue
        rets, meds, hits = acc[(kind, hz)]
        rets.append(r)
        meds.append(ws[0])
        hits.append(ws[1])
    out = {}
    for kind in SIGNALS:
        out[kind] = {}
        for hz in HORIZONS:
            rets, meds, hits = acc.get((kind, hz), ([], [], []))
            out[kind][str(hz)] = None if not rets else {
                "n": len(rets),
                "med": float(np.median(rets)) * 100,
                "hit": float(np.mean(np.array(rets) > 0)) * 100,
                "base_med": float(np.median(meds)) * 100,
                "base_hit": float(np.mean(hits)) * 100,
            }
    return {"labels": SIGNALS, "horizons": list(HORIZONS), "weeks": HISTORY_WEEKS, "stats": out}
