"""Weekly price history for the stock universe, kept between runs.

TradingView's scanner gives no price history, only the current and previous weekly bar. Past
weekly bars come from Yahoo Finance (split-adjusted, not dividend-adjusted, as on TradingView
charts), and are saved in CACHE_PATH so later runs need not ask Yahoo again:

- A stock whose saved history reaches last week is brought up to date with TradingView's bar
  for this week, with no Yahoo request. The bars are matched on last week's close, so a split
  (which changes every past price) is noticed.
- A stock whose saved history is older, or doesn't match, gets the last few months from Yahoo,
  merged in when the overlapping weeks agree, and its full history again when they don't.
- A stock with no saved history gets its full history.

Yahoo throttles large downloads, so a refused batch is retried after a pause, the largest
companies go first, and stocks still missing are counted on the pages.
"""
from __future__ import annotations

import gzip
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE_PATH = Path(__file__).with_name(".cache") / "weekly.pkl.gz"
CACHE_VERSION = 1
HISTORY = "10y"             # full history: enough weekly bars for every indicator to settle
RECENT = "3mo"              # catch-up download for a saved history that is a few weeks behind
MATCH = 0.003               # closes from two sources agree when within 0.3%
MERGE_MATCH = 0.005         # saved and fresh Yahoo closes agree when within 0.5%
STALE_WEEKS = 8             # saved histories this far behind are dropped
RETRY_MISSING_DAYS = 7      # a stock Yahoo doesn't know is tried again after this long
BATCH = 200                 # tickers per Yahoo request batch
TIME_BUDGET_S = 900         # stop asking Yahoo after this long, and report what is missing
THROTTLED = 0.5             # a batch with more than this share missing means Yahoo is refusing
BACKOFF_S = (30, 60, 120)   # pauses before retrying a refused batch
MIN_REFUSED = 20            # fewer missing than this is never treated as refusal
# Liquidity floor for the weekly screens, on the 10-day average as in screener.py: the day's volume
# is partial while a market is open, and would make the stock list change from run to run.
MIN_VOLUME = 200_000
VOLUME_FIELD = "average_volume_10d_calc"

# Yahoo symbol suffixes per TradingView exchange, tried in order. Exchanges left out are not on
# Yahoo (Abu Dhabi, Moscow, Lagos, Nairobi, Muscat, Iceland). Bursa Malaysia uses numeric codes,
# found with Yahoo's search.
YAHOO_SUFFIX = {
    "NASDAQ": [""], "NYSE": [""], "AMEX": [""], "CBOE": [""], "OTC": [""],
    "NSE": [".NS"], "BSE": [".BO"], "LSE": [".L"], "TSE": [".T"], "HKEX": [".HK"],
    "SSE": [".SS"], "SZSE": [".SZ"], "ASX": [".AX"], "TSX": [".TO"], "TSXV": [".V"],
    "XETR": [".DE"], "TWSE": [".TW"], "TPEX": [".TWO"], "SIX": [".SW"], "OMXSTO": [".ST"],
    "OSL": [".OL"], "OMXCOP": [".CO"], "OMXHEX": [".HE"], "MIL": [".MI"], "BME": [".MC"],
    "SGX": [".SI"], "JSE": [".JO"], "BMFBOVESPA": [".SA"], "IDX": [".JK"], "SET": [".BK"],
    "TADAWUL": [".SR"], "TASE": [".TA"], "NZX": [".NZ"], "BMV": [".MX"], "BIST": [".IS"],
    "GPW": [".WA"], "VIE": [".VI"], "ATHEX": [".AT"], "KSE": [".KW"], "QSE": [".QA"],
    "BCBA": [".BA"], "BCS": [".SN"], "BVL": [".LM"], "EGX": [".CA"], "PSE": [".PS"],
    "KRX": [".KS", ".KQ"],  # KOSPI or KOSDAQ; TradingView doesn't say which
    "HOSE": [".VN"], "DFM": [".AE"], "PSX": [".KA"], "BVB": [".RO"], "BET": [".BD"],
}
# Euronext: the listing country's market first, then the others (Airbus is Dutch but trades in Paris)
EURONEXT_SUFFIX = {"France": ".PA", "Netherlands": ".AS", "Belgium": ".BR", "Portugal": ".LS", "Ireland": ".IR"}
SEARCH_EXCHANGE = {"MYX": ("KLS", ".KL")}  # exchanges found with Yahoo's search: Yahoo code, suffix

TV_WEEK = ["high|1W", "low|1W", "close|1W", "close[1]|1W"]


def yahoo_candidates(exchange: str, name: str, country: str | None) -> list[str]:
    if exchange == "EURONEXT":
        first = EURONEXT_SUFFIX.get(country or "")
        suffixes = [first] if first else []
        suffixes += [s for s in EURONEXT_SUFFIX.values() if s != first]
    else:
        suffixes = YAHOO_SUFFIX.get(exchange, [])
    if exchange == "HKEX":
        name = name.zfill(4)
    elif exchange == "BMV":
        name = name.replace("/", "")            # AMX/B -> AMXB
    else:
        name = name.rstrip(".")                 # BP. -> BP (London)
        name = name.replace("_", "-")           # NOVO_B -> NOVO-B
        name = name.replace("/", "-").replace(".", "-")  # BRK.B -> BRK-B, BT.A -> BT-A
    return [name + s for s in suffixes]


def scan(scan_url: str, payload: dict) -> list[dict]:
    """Rows from the scanner. It now and then rejects a valid request, so a failure is retried."""
    for pause in (3, 10, None):
        try:
            response = requests.post(scan_url, json=payload, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            response.raise_for_status()
            return response.json().get("data") or []
        except requests.RequestException as exc:
            if pause is None:
                raise
            print(f"  scanner: {exc!r}; trying again in {pause}s", file=sys.stderr)
            time.sleep(pause)
    return []


def universe_filter(min_market_cap: float) -> list[dict]:
    """The stocks the weekly and fundamental screens cover."""
    return [
        {"left": "market_cap_basic", "operation": "egreater", "right": min_market_cap},
        {"left": VOLUME_FIELD, "operation": "greater", "right": MIN_VOLUME},
        {"left": "is_primary", "operation": "equal", "right": True},
    ]


def fetch_universe(scan_url: str, stock_types: dict, min_market_cap: float) -> pd.DataFrame:
    columns = ["name", "exchange", "description", "sector", "industry", "country", "currency",
               "market_cap_basic", "close", VOLUME_FIELD, "average_volume_90d_calc", "Perf.1M", "Perf.W", *TV_WEEK, "ATR|1W",
               "SMA50", "SMA50[1]", "SMA200", "SMA200[1]"]
    rows, offset = [], 0
    while True:
        data = scan(scan_url, {
            "markets": [],
            "columns": columns,
            "filter": universe_filter(min_market_cap),
            "filter2": stock_types,
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
            "range": [offset, offset + 1000],
            "options": {"lang": "en"},
        })
        rows += [[row["s"], *row["d"]] for row in data]
        offset += len(data)
        if len(data) < 1000:
            break
    df = pd.DataFrame(rows, columns=["ticker", *columns])
    df["candidates"] = [yahoo_candidates(e, n, c) or None if e not in SEARCH_EXCHANGE else ["?"]
                        for e, n, c in zip(df["exchange"], df["name"], df["country"])]
    return df


def benchmark_row(scan_url: str, ticker: str, yahoo: str) -> dict:
    """A row for an index, in the shape the universe has, with TradingView's current weekly bar."""
    data = scan(scan_url, {"markets": [], "symbols": {"tickers": [ticker]}, "columns": TV_WEEK, "range": [0, 1]})
    return {"ticker": ticker, "candidates": [yahoo], **(dict(zip(TV_WEEK, data[0]["d"])) if data else {})}


# --------------------------------------------------------------------------- weeks

def monday(now: datetime) -> pd.Timestamp:
    return pd.Timestamp(now.date()) - pd.Timedelta(days=now.weekday())


def week_is_complete(week_start: pd.Timestamp, now: datetime) -> bool:
    """Weekly bars are labelled by their Monday; a week is complete from Saturday (UTC)."""
    return now.date() >= (week_start + pd.Timedelta(days=5)).date()


def with_tradingview_week(df: pd.DataFrame, row: dict, now: datetime) -> tuple[pd.DataFrame, bool]:
    """Use TradingView's bar for the current week: replace the last bar, or add it when the
    history ends last week. The bars are matched on last week's close, so nothing changes when
    the two sources disagree (for example right after a split only one of them has applied).
    Returns the bars and whether TradingView's bar was used."""
    tv = [row.get(k) for k in TV_WEEK]
    if any(v is None or not np.isfinite(v) for v in tv) or len(df) < 2:
        return df, False
    high, low, close, prev = tv
    same = lambda a, b: abs(a / b - 1) < MATCH  # noqa: E731
    this_monday = monday(now)
    if df.index[-1] >= this_monday and same(prev, df["Close"].iloc[-2]):
        df = df.copy()
        df.iloc[-1] = [high, low, close]
        return df, True
    if df.index[-1] < this_monday and same(prev, df["Close"].iloc[-1]):
        new = pd.DataFrame({"High": [high], "Low": [low], "Close": [close]}, index=[this_monday])
        return pd.concat([df, new]), True
    return df, False


# --------------------------------------------------------------------------- Yahoo

class Yahoo:
    """Weekly bars from Yahoo, in batches, within one time budget shared by every call."""

    def __init__(self):
        import yfinance as yf

        self.yf = yf
        self.start = time.monotonic()
        self.requested = 0

    def left(self) -> float:
        return TIME_BUDGET_S - (time.monotonic() - self.start)

    def _fetch(self, chunk: list[str], period: str) -> tuple[dict[str, pd.DataFrame], list[str]]:
        data = self.yf.download(chunk, period=period, interval="1wk", auto_adjust=False,
                                progress=False, threads=True, group_by="column")
        got, missing = {}, []
        for sym in chunk:
            try:
                df = pd.DataFrame({k: data[k][sym] for k in ("High", "Low", "Close")}).dropna()
            except KeyError:
                df = pd.DataFrame()
            if len(df):
                df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
                got[sym] = df
            else:
                missing.append(sym)
        return got, missing

    def weekly(self, symbols: list[str], period: str) -> dict[str, pd.DataFrame]:
        """When most of a batch comes back empty, Yahoo is refusing requests: wait and retry it,
        with longer pauses each time. Some symbols are simply unknown to Yahoo, so a batch that
        is mostly filled is accepted as it is."""
        bars = {}
        todo = list(dict.fromkeys(symbols))
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            size = len(chunk)
            for pause in (0, *BACKOFF_S):
                if pause > self.left():
                    break
                if pause:
                    print(f"  Yahoo refused {len(chunk)} of a batch; waiting {pause}s", file=sys.stderr)
                    time.sleep(pause)
                self.requested += len(chunk)
                got, chunk = self._fetch(chunk, period)
                bars.update(got)
                if len(chunk) <= THROTTLED * size or len(chunk) < MIN_REFUSED:
                    break  # mostly filled, or a handful: what is left is unknown to Yahoo, not refused
            if self.left() <= 0:
                print(f"  time budget used up; {max(len(todo) - i - BATCH, 0)} symbols not requested",
                      file=sys.stderr)
                break
        return bars

    def search(self, query: str, exchange: str) -> str | None:
        try:
            quotes = self.yf.Search(query, max_results=8).quotes
        except Exception:  # noqa: BLE001 - a failed lookup just leaves the stock out
            return None
        return next((q["symbol"] for q in quotes if q.get("exchange") == exchange), None)


# --------------------------------------------------------------------------- cache

def load_cache(path: Path = CACHE_PATH) -> dict:
    try:
        with gzip.open(path, "rb") as f:
            cache = pickle.load(f)
        if cache.get("version") == CACHE_VERSION:
            return cache
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
        pass
    return {"version": CACHE_VERSION, "bars": {}, "symbols": {}, "missing": {}, "support": {}}


def save_cache(cache: dict, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    print(f"  saved weekly history for {len(cache['bars'])} stocks ({path.stat().st_size / 1e6:.0f} MB)",
          file=sys.stderr)


def _merge(saved: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame | None:
    """Saved history followed by fresh bars, or None if they disagree where they overlap
    (a split or a data correction since the history was saved)."""
    overlap = saved.index.intersection(recent.index[:-1])  # the last fresh bar may be partial
    if not len(overlap):
        return None
    a, b = saved.loc[overlap, "Close"].to_numpy(float), recent.loc[overlap, "Close"].to_numpy(float)
    if (np.abs(a / b - 1) > MERGE_MATCH).any():
        return None
    return pd.concat([saved[saved.index < recent.index[0]], recent])


def load_frames(rows: list[dict], cache: dict, now: datetime, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    """Weekly high/low/close per ticker, ending with TradingView's bar for this week where it
    matches. Updates `cache` in place."""
    saved_bars, symbols, missing = cache["bars"], cache["symbols"], cache["missing"]
    this_monday = monday(now)
    frames: dict[str, pd.DataFrame] = {}
    recent, full = [], []
    for row in rows:
        t = row["ticker"]
        saved = None if refresh else saved_bars.get(t)
        if saved is not None:
            saved = saved.astype(float)
            df, used_tv = with_tradingview_week(saved, row, now)
            if used_tv and saved.index[-1] >= this_monday - pd.Timedelta(weeks=1):
                frames[t] = df
            elif t in symbols:
                recent.append(row)
            else:
                full.append(row)
        elif row.get("candidates"):
            full.append(row)

    yahoo = Yahoo()
    fetched: dict[str, pd.DataFrame] = {}
    # saved histories a few weeks behind: catch up, and fetch in full where they don't match
    if recent:
        got = yahoo.weekly([symbols[r["ticker"]] for r in recent], RECENT)
        for row in recent:
            t = row["ticker"]
            new = got.get(symbols[t])
            merged = _merge(saved_bars[t].astype(float), new) if new is not None else None
            if merged is not None:
                fetched[t] = merged
            else:
                full.append(row)

    # full histories, trying each candidate symbol in turn
    today = now.date()
    pending = []
    for row in full:
        t = row["ticker"]
        if t in symbols:
            pending.append((row, [symbols[t]]))
        elif t in missing and (today - missing[t]).days < RETRY_MISSING_DAYS:
            continue
        else:
            pending.append((row, list(row["candidates"])))
    for row, cands in pending:
        if cands == ["?"]:  # looked up with Yahoo's search
            code, suffix = SEARCH_EXCHANGE[row["exchange"]]
            if yahoo.left() <= 0:
                cands.clear()
                continue
            found = yahoo.search(row["name"], code) or yahoo.search(row.get("description") or "", code)
            cands[:] = [found] if found and found.endswith(suffix) else []
            if not cands:
                missing[row["ticker"]] = today
    pending = [p for p in pending if p[1]]
    while pending and yahoo.left() > 0:
        got = yahoo.weekly([c[0] for _, c in pending], HISTORY)
        nxt = []
        for row, cands in pending:
            t = row["ticker"]
            if cands[0] in got:
                fetched[t], symbols[t] = got[cands[0]], cands[0]
                missing.pop(t, None)
            elif yahoo.left() <= 0:
                pass  # may not have been requested at all
            elif len(cands) > 1:
                nxt.append((row, cands[1:]))
            else:
                missing[t] = today
                symbols.pop(t, None)
        pending = [p for p in nxt if p[1]]

    for row in rows:
        t = row["ticker"]
        if t in fetched:
            frames[t] = with_tradingview_week(fetched[t], row, now)[0]
            saved_bars.pop(t, None)

    # save complete weeks only; drop histories that have fallen far behind
    for t, df in frames.items():
        done = df[[week_is_complete(w, now) for w in df.index]]
        if len(done):
            saved_bars[t] = done.astype("float32")
    cutoff = this_monday - pd.Timedelta(weeks=STALE_WEEKS)
    for t in [t for t, df in saved_bars.items() if df.index[-1] < cutoff]:
        del saved_bars[t]

    stats = {"from_cache": len(frames) - len(fetched), "from_yahoo": len(fetched),
             "yahoo_requests": yahoo.requested, "yahoo_seconds": round(time.monotonic() - yahoo.start)}
    print(f"  weekly history: {stats['from_cache']} from the saved history, {stats['from_yahoo']} from Yahoo "
          f"({stats['yahoo_requests']} requests, {stats['yahoo_seconds']}s)", file=sys.stderr)
    return frames, stats
