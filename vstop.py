"""Stocks whose weekly Volatility Stop has just turned up.

This is TradingView's built-in "Volatility Stop" (VStop) with length 20, source close and
multiplier 2, on weekly bars. A stock is listed when the VStop flips from down to up: in the
last completed week, or in the week in progress (which can still flip back before Friday's
close).

TradingView's scanner does not offer VStop or price history, so past weekly bars come from
Yahoo Finance, and the week in progress comes from TradingView's scanner (Yahoo is often a week
behind outside North America and London). Yahoo throttles large downloads, so a refused
batch is retried after a pause, the largest companies go first, and stocks Yahoo still does
not return are counted on the page.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

VSTOP_LENGTH = 20          # ATR length, in weeks
VSTOP_MULTIPLIER = 2.0     # stop distance in ATRs
VSTOP_MIN_MARKET_CAP = 1e9   # USD; about 6,000 stocks worldwide
VSTOP_MIN_VOLUME = 200_000   # same liquidity floor as the momentum screen
HISTORY = "10y"            # enough weekly bars for the ATR and the stop's trend state to settle
ATR_CHECK_TOLERANCE = 0.03  # history counts as matching TradingView if weekly ATR(14) is within 3%
BATCH = 200                # tickers per Yahoo request batch
TIME_BUDGET_S = 900        # stop asking Yahoo after this long, and report what is missing
THROTTLED = 0.5            # a batch with more than this share missing means Yahoo is refusing
BACKOFF_S = (30, 60, 120)  # pauses before retrying a refused batch

# Yahoo symbol suffix per TradingView exchange. Exchanges left out (KRX, where KOSPI and
# KOSDAQ can't be told apart, and Bursa Malaysia, where Yahoo uses numeric codes) are skipped.
YAHOO_SUFFIX = {
    "NASDAQ": "", "NYSE": "", "AMEX": "", "NSE": ".NS", "BSE": ".BO", "LSE": ".L", "TSE": ".T",
    "HKEX": ".HK", "SSE": ".SS", "SZSE": ".SZ", "ASX": ".AX", "TSX": ".TO", "TSXV": ".V",
    "XETR": ".DE", "TWSE": ".TW", "TPEX": ".TWO", "SIX": ".SW", "OMXSTO": ".ST", "OSL": ".OL",
    "OMXCOP": ".CO", "OMXHEX": ".HE", "MIL": ".MI", "BME": ".MC", "SGX": ".SI", "JSE": ".JO",
    "BMFBOVESPA": ".SA", "IDX": ".JK", "SET": ".BK", "TADAWUL": ".SR", "TASE": ".TA", "NZX": ".NZ",
    "BMV": ".MX", "BIST": ".IS", "GPW": ".WA", "VIE": ".VI", "ATHEX": ".AT", "KSE": ".KW",
    "QSE": ".QA", "BCBA": ".BA", "BCS": ".SN", "BVL": ".LM", "EGX": ".CA", "PSE": ".PS",
}
EURONEXT_SUFFIX = {"France": ".PA", "Netherlands": ".AS", "Belgium": ".BR", "Portugal": ".LS", "Ireland": ".IR"}


def yahoo_symbol(exchange: str, name: str, country: str | None) -> str | None:
    suffix = EURONEXT_SUFFIX.get(country or "") if exchange == "EURONEXT" else YAHOO_SUFFIX.get(exchange)
    if suffix is None:
        return None
    if exchange == "HKEX":
        name = name.zfill(4)
    elif exchange == "BMV":
        name = name.replace("/", "")            # AMX/B -> AMXB
    else:
        name = name.rstrip(".")                 # BP. -> BP (London)
        name = name.replace("_", "-")           # NOVO_B -> NOVO-B
        name = name.replace("/", "-").replace(".", "-")  # BRK.B -> BRK-B, BT.A -> BT-A
    return name + suffix


def fetch_universe(scan_url: str, stock_types: dict, min_market_cap: float) -> pd.DataFrame:
    columns = ["name", "exchange", "description", "sector", "industry", "country", "currency",
               "market_cap_basic", "close", "volume", "Perf.1M", "Perf.W",
               "high|1W", "low|1W", "close|1W", "close[1]|1W", "ATR|1W",
               "SMA50", "SMA50[1]", "SMA200", "SMA200[1]"]
    rows, offset = [], 0
    while True:
        response = requests.post(
            scan_url,
            json={
                "markets": [],
                "columns": columns,
                "filter": [
                    {"left": "market_cap_basic", "operation": "egreater", "right": min_market_cap},
                    {"left": "volume", "operation": "greater", "right": VSTOP_MIN_VOLUME},
                    {"left": "is_primary", "operation": "equal", "right": True},
                ],
                "filter2": stock_types,
                "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
                "range": [offset, offset + 1000],
                "options": {"lang": "en"},
            },
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
        rows += [[row["s"], *row["d"]] for row in result["data"]]
        offset += len(result["data"])
        if not result["data"] or offset >= result["totalCount"]:
            break
    df = pd.DataFrame(rows, columns=["ticker", *columns])
    df["yahoo"] = [yahoo_symbol(e, n, c) for e, n, c in zip(df["exchange"], df["name"], df["country"])]
    return df


def _fetch(yf, chunk: list[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    data = yf.download(chunk, period=HISTORY, interval="1wk", auto_adjust=False,
                       progress=False, threads=True, group_by="column")
    got, missing = {}, []
    for sym in chunk:
        try:
            df = pd.DataFrame({k: data[k][sym] for k in ("High", "Low", "Close")}).dropna()
        except KeyError:
            df = pd.DataFrame()
        if len(df):
            got[sym] = df
        else:
            missing.append(sym)
    return got, missing


def download_weekly(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Weekly high/low/close per Yahoo symbol, split-adjusted but not dividend-adjusted (as on
    TradingView charts), in the order given.

    When most of a batch comes back empty, Yahoo is refusing requests: wait and retry it, with
    longer pauses each time. Some symbols are simply unknown to Yahoo, so a batch that is
    mostly filled is accepted as it is. Stops at TIME_BUDGET_S.
    """
    import yfinance as yf

    start, bars, skipped = time.monotonic(), {}, 0
    todo = list(dict.fromkeys(symbols))
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        size = len(chunk)
        for pause in (0, *BACKOFF_S):
            if time.monotonic() - start + pause > TIME_BUDGET_S:
                break
            if pause:
                print(f"  Yahoo refused {len(chunk)} of a batch; waiting {pause}s", file=sys.stderr)
                time.sleep(pause)
            got, chunk = _fetch(yf, chunk)
            bars.update(got)
            if len(chunk) <= THROTTLED * size:
                break  # mostly filled: what is left is unknown to Yahoo, not refused
        if time.monotonic() - start > TIME_BUDGET_S:
            skipped = len(todo) - i - BATCH
            print(f"  time budget used up; {max(skipped, 0)} symbols not requested", file=sys.stderr)
            break
    print(f"  Yahoo: {len(bars)} of {len(todo)} symbols in {time.monotonic() - start:.0f}s", file=sys.stderr)
    return bars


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


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> float:
    """Latest ta.atr(length), to compare with TradingView's ATR|1W (which is length 14)."""
    prev = np.r_[np.nan, close[:-1]]
    tr = np.fmax(high - low, np.fmax(np.abs(high - prev), np.abs(low - prev)))
    tr[0] = high[0] - low[0]
    if len(tr) < length:
        return float("nan")
    atr = tr[:length].mean()
    for x in tr[length:]:
        atr = (atr * (length - 1) + x) / length
    return float(atr)


def week_is_complete(week_start: pd.Timestamp, now: datetime) -> bool:
    """Yahoo labels weekly bars by their Monday; a week is complete from Saturday (UTC)."""
    return now.date() >= (week_start + pd.Timedelta(days=5)).date()


def with_tradingview_week(df: pd.DataFrame, row: dict, now: datetime) -> pd.DataFrame:
    """Use TradingView's bar for the current week: replace Yahoo's, or add it when Yahoo lags.

    The bars are matched on last week's close, so nothing changes when the two sources disagree
    (for example right after a split that only one of them has applied).
    """
    tv = [row.get(k) for k in ("high|1W", "low|1W", "close|1W", "close[1]|1W")]
    if any(v is None or not np.isfinite(v) for v in tv) or len(df) < 2:
        return df
    high, low, close, prev = tv
    same = lambda a, b: abs(a / b - 1) < 0.003  # noqa: E731
    this_monday = (pd.Timestamp(now.date()) - pd.Timedelta(days=now.weekday()))
    if df.index[-1] >= this_monday and same(prev, df["Close"].iloc[-2]):
        df = df.copy()
        df.iloc[-1] = [high, low, close]
    elif df.index[-1] < this_monday and same(prev, df["Close"].iloc[-1]):
        new = pd.DataFrame({"High": [high], "Low": [low], "Close": [close]}, index=[this_monday])
        df = pd.concat([df, new])
    return df


def weekly_frame(row: dict, bars: dict[str, pd.DataFrame], now: datetime) -> pd.DataFrame | None:
    """A stock's weekly bars: Yahoo's history with TradingView's bar for the current week."""
    df = bars.get(row["yahoo"]) if row.get("yahoo") else None
    if df is None or not len(df):
        return None
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return with_tradingview_week(df, row, now)


def atr_check(df: pd.DataFrame, row: dict) -> tuple[float, bool]:
    """How far the weekly ATR(14) from this history is from TradingView's, in %, and whether
    that is within ATR_CHECK_TOLERANCE. Yahoo's history sometimes has bad bars TradingView doesn't."""
    h, l, c = (df[k].to_numpy(float) for k in ("High", "Low", "Close"))
    tv_atr = row.get("ATR|1W")
    gap = (wilder_atr(h, l, c) / tv_atr - 1) * 100 if tv_atr else float("nan")
    return gap, bool(np.isfinite(gap) and abs(gap) <= ATR_CHECK_TOLERANCE * 100)


def find_flips(universe: pd.DataFrame, bars: dict[str, pd.DataFrame], now: datetime | None = None) -> pd.DataFrame:
    now = now or datetime.now(timezone.utc)
    out = []
    for row in universe.to_dict("records"):
        df = weekly_frame(row, bars, now)
        if df is None or len(df) < VSTOP_LENGTH + 10:
            continue
        h, l, c = (df[k].to_numpy(float) for k in ("High", "Low", "Close"))
        stop, up = volatility_stop(h, l, c)
        # bad highs or lows in Yahoo's history widen the stop
        atr_gap, matches_tv = atr_check(df, row)
        last = len(df) - 1
        live = not week_is_complete(df.index[last], now)
        # check the week in progress first, then the last completed week
        for i, kind in ((last, "live" if live else "done"), (last - 1 if live else None, "done")):
            if i is None or i < 1 or not (up[i] and not up[i - 1]):
                continue
            below = 0
            while i - 1 - below >= 0 and not up[i - 1 - below]:
                below += 1
            closes = df["Close"].to_numpy(float)
            out.append({
                **row,
                "week": kind,
                "flip_week": df.index[i].strftime("%Y-%m-%d"),
                "weeks_below": below,
                "flip_week_pct": (closes[i] / closes[i - 1] - 1) * 100,
                "vstop": stop[last],
                "last_close": closes[last],
                "vs_vstop": (closes[last] / stop[last] - 1) * 100,
                "up_now": bool(up[last]),
                "atr_gap": atr_gap,
                "matches_tv": matches_tv,
            })
            break
    return pd.DataFrame(out)


def load(scan_url: str, stock_types: dict, min_market_cap: float = VSTOP_MIN_MARKET_CAP,
         extra: tuple[str, ...] = ()) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """The stock universe and its weekly bars (plus any `extra` Yahoo symbols, fetched first)."""
    universe = fetch_universe(scan_url, stock_types, min_market_cap)
    mapped = universe[universe["yahoo"].notna()]
    print(f"Weekly: {len(universe)} stocks >= ${min_market_cap:,.0f}, {len(mapped)} with a Yahoo symbol; "
          "downloading weekly bars...", file=sys.stderr)
    bars = download_weekly([*extra, *mapped["yahoo"].tolist()])
    info = {
        "universe": len(universe),
        "checked": int(mapped["yahoo"].isin(bars.keys()).sum()),
        "min_market_cap": min_market_cap,
    }
    return universe, bars, info


def run(scan_url: str, stock_types: dict, min_market_cap: float = VSTOP_MIN_MARKET_CAP) -> tuple[pd.DataFrame, dict]:
    universe, bars, info = load(scan_url, stock_types, min_market_cap)
    return flips_with_meta(universe, bars, info)


def flips_with_meta(universe: pd.DataFrame, bars: dict[str, pd.DataFrame], info: dict) -> tuple[pd.DataFrame, dict]:
    flips = find_flips(universe, bars)
    meta = {**info, "length": VSTOP_LENGTH, "multiplier": VSTOP_MULTIPLIER}
    print(f"VStop: checked {meta['checked']} of {meta['universe']}; "
          f"{int((flips.get('week') == 'done').sum()) if len(flips) else 0} turned up last week, "
          f"{int((flips.get('week') == 'live').sum()) if len(flips) else 0} this week so far", file=sys.stderr)
    return flips, meta
