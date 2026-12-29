#!/usr/bin/env python3
"""
Reproduce a TradingView stock screen over the *global* equity universe using
TradingView's free, public scanner endpoint. No paid TradingView plan required.

The same five filters are also run over ETFs and over crypto pairs (spot and perpetual
swaps) as separate asset classes. Each output row carries `asset_class` ("stock", "etf"
or "crypto"); the HTML view opens on stocks and has a switch for the others. Futures and
indices are in none of them.

ETFs are also compared with the S&P 500. `vs_spx_1m` (and 3m, 6m) is the ETF's performance
over that period converted to USD, minus SPX's, in percentage points. The conversion matters:
an S&P 500 tracker priced in pounds seems to beat SPX whenever the pound falls. The HTML view
can swap filter 2 for "beats SPX" over 1, 3 or 6 months on ETFs, and switch filter 4 off for
them; the CSV always applies the filters as written.

Stocks are limited to each company's primary listing, as the weekly screens are (history.py).
That removes duplicates such as BCBA:MSFT, and also US-traded ADRs whose main listing is abroad.

Filters (a row must pass ALL five):
  1. Price within 10% of its 52-week high: (price_52_week_high / close) - 1
     is between MIN_PCT_BELOW_52W_HIGH and MAX_PCT_BELOW_52W_HIGH.
  2. 1-month performance  > MIN_1M_PERF_PCT   (Perf.1M is in PERCENT units)
  3. 10-day average volume > MIN_VOLUME. The average, not the day's volume, so that a run early
     in a market's trading day doesn't drop its stocks.
  4. close > SMA20
  5. close > SMA200

Why some filters run server-side and two run client-side
--------------------------------------------------------
TradingView exposes a per-market endpoint (e.g. /america/scan) and a combined
/global/scan endpoint. Scanning *all* markets at once requires the global
endpoint. Empirically, the global endpoint rejects any column-to-column
comparison involving the SMA fields with:

    400 Bad Request {"error":"Incompatible types: number and null"}

(the same comparison works fine on a single-market endpoint). So the three
price/perf/volume predicates run server-side, and the two SMA comparisons are
applied client-side on TradingView's *own* SMA20/SMA200 values — numerically
identical to a server-side filter, just evaluated locally. See VERIFY.md notes.

Tune any threshold via the named constants below.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# Tunable thresholds  (edit these)                                            #
# --------------------------------------------------------------------------- #
# Filter 1: how far below the 52-week high the close may sit.
# Bound is on (price_52_week_high / close) - 1, i.e. 0.10 == "within 10% of high".
MIN_PCT_BELOW_52W_HIGH = 0.00
MAX_PCT_BELOW_52W_HIGH = 0.10

MIN_1M_PERF_PCT = 10.0      # Filter 2: Perf.1M threshold, in PERCENT (10 == +10%)
MIN_VOLUME = 200_000        # Filter 3: minimum share volume, on VOLUME_FIELD
VOLUME_FIELD = "average_volume_10d_calc"  # "volume" is the latest day's, partial while a market is open

REQUIRE_ABOVE_SMA20 = True   # Filter 4: close > SMA20
REQUIRE_ABOVE_SMA200 = True  # Filter 5: close > SMA200

PRIMARY_LISTINGS_ONLY = True  # Stocks only: one row per company, no secondary listings or ADRs

# --------------------------------------------------------------------------- #

# Fields pulled from the scanner (names verified against the installed package
# and confirmed to return real values from the live endpoint).
FIELDS = [
    "name",
    "close",
    "volume",
    VOLUME_FIELD,
    "price_52_week_high",
    "Perf.1M",
    "Perf.3M",
    "Perf.6M",
    "SMA20",
    "SMA200",
    "market_cap_basic",
    "sector",
    "exchange",
    # display-only fields for the HTML view
    "description",
    "industry",
    "country",
    "currency",
    # ETFs only; aum is in USD
    "aum",
    "expense_ratio",
    "focus.tr",
    "leveraged_flag",
    "leverage_ratio",
]

SCAN_URL = "https://scanner.tradingview.com/global/scan"
BENCHMARK = "SP:SPX"
# Currencies quoted in hundredths (pence, agorot, cents) move with their parent currency
MINOR_UNITS = {"GBX": "GBP", "ILA": "ILS", "ZAC": "ZAR"}

VIEW_TEMPLATE = Path(__file__).with_name("screener_view.html")

PAGE_SIZE = 500  # rows per request; the endpoint is paginated via range [offset, offset+n]


def _expr(left: str, operation: str, right) -> dict:
    return {"expression": {"left": left, "operation": operation, "right": right}}


def _all(*operands: dict) -> dict:
    return {"operation": {"operator": "and", "operands": list(operands)}}


# Which instruments count as each asset class. STOCK_TYPES is the default the
# tradingview-screener package used to send: common and preferred shares,
# depositary receipts and non-ETF funds, excluding pre-IPO listings. Without it the
# global scanner also returns crypto, ETFs, futures and indices.
STOCK_TYPES = {
    "operator": "and",
    "operands": [
        {
            "operation": {
                "operator": "or",
                "operands": [
                    _all(_expr("type", "equal", "stock"), _expr("typespecs", "has", ["common"])),
                    _all(_expr("type", "equal", "stock"), _expr("typespecs", "has", ["preferred"])),
                    _all(_expr("type", "equal", "dr")),
                    _all(
                        _expr("type", "equal", "fund"),
                        _expr("typespecs", "has_none_of", ["etf", "mutual", "closedend"]),
                    ),
                ],
            }
        },
        _expr("typespecs", "has_none_of", ["pre-ipo"]),
    ],
}
CRYPTO_TYPES = {
    "operator": "and",
    "operands": [
        _expr("typespecs", "has", ["crypto"]),
        _expr("type", "in_range", ["spot", "swap"]),  # tradable pairs and perpetuals, not indices
    ],
}
ETF_TYPES = {"operator": "and", "operands": [_expr("typespecs", "has", ["etf"])]}
ASSET_CLASSES = {"stock": STOCK_TYPES, "etf": ETF_TYPES, "crypto": CRYPTO_TYPES}


def build_payload(offset: int, asset_class: str) -> dict:
    """Build a request for TradingView's public global scanner endpoint."""
    momentum = [{"left": "Perf.1M", "operation": "greater", "right": MIN_1M_PERF_PCT}]
    if asset_class == "etf":
        momentum = []  # applied in apply_client_side_filters, which also keeps SPX beaters
    listing = []
    if asset_class == "stock" and PRIMARY_LISTINGS_ONLY:
        listing = [{"left": "is_primary", "operation": "equal", "right": True}]
    return {
        "markets": [],
        "filter2": ASSET_CLASSES[asset_class],
        "symbols": {"query": {"types": []}, "tickers": []},
        "options": {"lang": "en"},
        "columns": FIELDS,
        "filter": [
            {
                "left": "price_52_week_high",
                "operation": "in_range%",
                "right": [
                    "close",
                    1.0 + MIN_PCT_BELOW_52W_HIGH,
                    1.0 + MAX_PCT_BELOW_52W_HIGH,
                ],
            },
            *momentum,
            *listing,
            {"left": VOLUME_FIELD, "operation": "greater", "right": MIN_VOLUME},
        ],
        "sort": {"sortBy": "Perf.1M", "sortOrder": "desc"},
        "range": [offset, offset + PAGE_SIZE],
    }


def fetch_all() -> tuple[int, pd.DataFrame]:
    """Fetch every asset class and tag each row with its `asset_class`."""
    total = 0
    frames: list[pd.DataFrame] = []
    for asset_class in ASSET_CLASSES:
        count, df = fetch_class(asset_class)
        total += count
        frames.append(df.assign(asset_class=asset_class))
    return total, pd.concat(frames, ignore_index=True)


PERIODS = {"1m": "Perf.1M", "3m": "Perf.3M", "6m": "Perf.6M"}  # ETF comparisons with SPX


def fetch_perf(tickers: list[str], columns: list[str]) -> dict[str, dict[str, float | None]]:
    """Performance fields, in percent, for specific tickers."""
    response = requests.post(
        SCAN_URL,
        json={"markets": [], "symbols": {"tickers": tickers}, "columns": columns, "range": [0, len(tickers)]},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    rows = response.json().get("data") or []
    return {row["s"]: dict(zip(columns, row["d"])) for row in rows}


def add_vs_spx(df: pd.DataFrame) -> tuple[dict[str, float | None], pd.DataFrame]:
    """Add `vs_spx_1m`, `vs_spx_3m` and `vs_spx_6m` to ETF rows: performance over the period in
    USD minus SPX's, in points. Returns SPX's own performance per period too."""
    etf = df["asset_class"] == "etf"
    currency = df.loc[etf, "currency"].replace(MINOR_UNITS)
    pairs = {c: f"FX_IDC:{c}USD" for c in currency.dropna().unique() if c != "USD"}
    perf = fetch_perf([BENCHMARK, *pairs.values()], list(PERIODS.values()))
    out, spx = df.copy(), {}
    for key, col in PERIODS.items():
        bench = perf.get(BENCHMARK, {}).get(col)
        spx[key] = bench
        if bench is None:
            print(f"  warning: no SPX {col}, so ETFs can't be compared with it", file=sys.stderr)
            out[f"vs_spx_{key}"] = float("nan")
            continue
        fx = {"USD": 0.0, **{c: perf[pair][col] for c, pair in pairs.items()
                             if pair in perf and perf[pair].get(col) is not None}}
        local = out.loc[etf, col].astype(float)
        in_usd = ((1 + local / 100) * (1 + currency.map(fx).astype(float) / 100) - 1) * 100
        out[f"vs_spx_{key}"] = in_usd - bench  # other rows, and unknown currencies, get NaN
    return spx, out


def fetch_class(asset_class: str) -> tuple[int, pd.DataFrame]:
    """Page through the entire server-side result set for one asset class."""
    offset = 0
    frames: list[pd.DataFrame] = []
    total = 0
    while True:
        response = requests.post(
            SCAN_URL,
            json=build_payload(offset, asset_class),
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
        total = result["totalCount"]
        rows = result["data"]
        df = pd.DataFrame(
            ([row["s"], *row["d"]] for row in rows),
            columns=["ticker", *FIELDS],
        )
        if df.empty:
            break
        frames.append(df)
        offset += len(df)
        if offset >= total:
            break
    if frames:
        return total, pd.concat(frames, ignore_index=True)
    return total, pd.DataFrame(columns=["ticker", *FIELDS])


def apply_client_side_filters(df: pd.DataFrame, min_market_cap: float | None,
                              etf_sma20: bool = True) -> pd.DataFrame:
    """`etf_sma20=False` keeps ETFs below their SMA20, for the HTML view's switch."""
    df = df.copy()

    # Filters 4 & 5: close above the moving averages (SMA values come from TV).
    # Rows with a null SMA cannot satisfy "close > SMA", so they are excluded.
    if REQUIRE_ABOVE_SMA20:
        df = df[(df["close"] > df["SMA20"]) | ((df["asset_class"] == "etf") & (not etf_sma20))]
    if REQUIRE_ABOVE_SMA200:
        df = df[df["close"] > df["SMA200"]]

    # Filter 2 for ETFs, which arrive without it. ETFs that beat SPX over 1, 3 or 6 months are
    # kept too, for the HTML view's "beats SPX" settings; main() leaves them out of the CSV.
    beats = (df["vs_spx_1m"] > 0) | (df["vs_spx_3m"] > 0) | (df["vs_spx_6m"] > 0)
    df = df[(df["Perf.1M"] > MIN_1M_PERF_PCT) | beats]

    # Optional microcap cut, stocks only (ETFs and crypto pairs have no market cap).
    # market_cap_basic is in USD. A stock with no market cap cannot be shown to
    # clear the bar, so it is dropped.
    if min_market_cap is not None:
        is_stock = df["asset_class"] == "stock"
        big_enough = df["market_cap_basic"].notna() & (df["market_cap_basic"] >= min_market_cap)
        df = df[~is_stock | big_enough]

    return df


def to_output(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "ticker": df["ticker"],
            "exchange": df["exchange"],
            "name": df["name"],
            "close": df["close"],
            "volume": df["volume"],
            "avg_volume_10d": df[VOLUME_FIELD],
            "market_cap": df["market_cap_basic"],
            "sector": df["sector"],
            "Perf.1M": df["Perf.1M"],
            # % the 52-week high sits above the close, matching filter 1's metric:
            # (price_52_week_high / close - 1) * 100
            "pct_below_52w_high": (df["price_52_week_high"] / df["close"] - 1.0) * 100.0,
            "SMA20": df["SMA20"],
            "SMA200": df["SMA200"],
            "asset_class": df["asset_class"],
            "aum": df["aum"],
            "vs_spx_1m": df["vs_spx_1m"],
        }
    )
    # stocks, then ETFs, then crypto; each by 1M performance, best first
    out["_order"] = out["asset_class"].map(list(ASSET_CLASSES).index)
    out = out.sort_values(["_order", "Perf.1M"], ascending=[True, False]).drop(columns="_order")
    return out.reset_index(drop=True)


def page_meta(page: str, links: list[dict] | None) -> dict:
    """Fields every page carries."""
    return {
        "page": page,
        "pages": links,
        "min_volume": MIN_VOLUME,
        # UTC with a Z suffix; the page shows it in the viewer's own time zone
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # Set by GitHub Actions. The page shows its Run button only when these are present,
        # so local copies and the Claude artifact (which can't reach GitHub) don't get one.
        "repo": os.environ.get("GITHUB_REPOSITORY"),
        "ref": os.environ.get("GITHUB_REF_NAME") or "main",
    }


def fill_template(meta: dict, view: pd.DataFrame) -> str:
    payload = '{"meta": %s, "rows": %s}' % (json.dumps(meta, default=float), view.to_json(orient="records"))
    payload = payload.replace("</", "<\\/")  # keep the JSON from closing the <script> tag
    return VIEW_TEMPLATE.read_text().replace("__DATA__", payload)


def stock_view(rows: pd.DataFrame, price: str = "close") -> dict:
    """The columns every stock page has."""
    return {
        "t": rows["ticker"],
        "ex": rows["exchange"],
        "co": rows["description"].fillna(rows["name"]),
        "se": rows["sector"],
        "in": rows["industry"],
        "ct": rows["country"],
        "mc": rows["market_cap_basic"],
        "px": rows[price],
        "cur": rows["currency"],
        "pf": rows["Perf.1M"],
        "vol": rows["average_volume_10d_calc"],
        "ac": "stock",
    }


def with_weekly(view: pd.DataFrame, weekly: dict | None) -> pd.DataFrame:
    """Add the weekly signals every page shares (RS, VStop direction, support) and the mini
    chart's closes to the rows that have weekly history. A page's own columns are kept."""
    if not weekly or view.empty:
        return view
    sig, sparks = weekly["signals"], weekly["sparks"]
    view = view.copy()
    for k in ("rs", "vu", "sk", "cf", "vst", "sl", "nh", "nho", "bk", "bkw"):
        own = view[k] if k in view else None
        shared = pd.Series([sig.get(t, {}).get(k) for t in view["t"]], index=view.index, dtype=object)
        view[k] = shared if own is None else own.where(own.notna(), shared)
    view["spk"] = [sparks[t][0] if t in sparks and sparks[t][0] else None for t in view["t"]]
    view["slo"] = [sparks[t][1] if t in sparks else None for t in view["t"]]
    view["shi"] = [sparks[t][2] if t in sparks else None for t in view["t"]]
    return view


def with_fundamentals(view: pd.DataFrame, fund: pd.DataFrame | None) -> pd.DataFrame:
    """Add the fundamental lists each stock is in, its outlook and its next report date, for the columns and
    filters every page shares."""
    if fund is None or view.empty:
        return view
    view, info = view.copy(), fund.set_index("ticker")
    for k in ("fn", "ne", "gr", "qu", "fp", "ol", "ng", "sq", "pk", "pr"):
        found = info[k].to_dict()
        view[k] = pd.Series([found.get(t) for t in view["t"]], index=view.index, dtype=object)
    return view


def write_charts(html_path: str, view: pd.DataFrame, weekly: dict | None) -> str | None:
    """Weekly bars for the page's stocks, in a file beside the page that it loads only when the
    Charts view is opened. Returns the file name for the page to fetch."""
    if not weekly or view.empty:
        return None
    charts = weekly["charts"]
    rows = {t: charts[t] for t in view["t"] if t in charts}
    if not rows:
        return None
    path = Path(html_path).with_suffix(".charts.json")
    path.write_text(json.dumps({"weeks": max(len(v[2]) // 11 for v in rows.values()), "rows": rows},
                               separators=(",", ":")))
    print(f"wrote {path} ({len(rows)} charts)", file=sys.stderr)
    return path.name


def weekly_meta(weekly: dict | None, empty_info: dict) -> dict:
    if not weekly:
        return {"weekly": empty_info, "breadth": None, "track": None}
    return {"weekly": weekly["info"], "breadth": weekly["breadth"], "track": weekly["track"]}


def render_vstop_html(weekly: dict | None, fund: pd.DataFrame | None, links: list[dict] | None, path: str) -> str:
    """The weekly VStop page: stocks whose weekly Volatility Stop just turned up."""
    import vstop

    flips = weekly["flips"] if weekly else pd.DataFrame()
    view = pd.DataFrame() if flips.empty else pd.DataFrame({
        **stock_view(flips, "last_close"),
        "wk": flips["week"],
        "vst": flips["vstop"],
        "vsd": flips["vs_vstop"],
        "fw": flips["flip_week_pct"],
        "wb": flips["weeks_below"],
        "dq": flips["matches_tv"].map({True: "OK", False: "Check"}),
        "dqg": flips["atr_gap"],
    }).sort_values("mc", ascending=False)
    meta = {
        **page_meta("vstop", links),
        "title": "Weekly VStop Turned Up",
        "min_market_cap": signals_floor(),
        "vstop": {"length": vstop.VSTOP_LENGTH, "multiplier": vstop.VSTOP_MULTIPLIER},
        **weekly_meta(weekly, empty_weekly_info()),
    }
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta["charts"] = write_charts(path, view, weekly)
    meta["group_total"] = weekly["info"].get("groups") if weekly else None
    return fill_template(meta, view)


def render_rs_html(weekly: dict | None, fund: pd.DataFrame | None, links: list[dict] | None, path: str) -> str:
    """The relative strength page: stocks beating the S&P 500 over the last 50 weeks."""
    import rs

    rows = weekly["rs"] if weekly else pd.DataFrame()
    view = pd.DataFrame() if rows.empty else pd.DataFrame({
        **stock_view(rows, "last_close"),
        "rs": rows["rs"],
        "rsp": rows["rs_prev"],
        "wa": rows["weeks_above"],
        "p50": rows["perf_50w"],
        "nw": rows["crossed"],
        "dq": rows["matches_tv"].map({True: "OK", False: "Check"}),
        "dqg": rows["atr_gap"],
    }).sort_values("rs", ascending=False)
    meta = {
        **page_meta("rs", links),
        "title": "Relative Strength vs SPX",
        "min_market_cap": signals_floor(),
        "rs": {"period": rs.RS_PERIOD, "benchmark": rs.RS_BENCHMARK},
        **weekly_meta(weekly, empty_weekly_info()),
    }
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta["charts"] = write_charts(path, view, weekly)
    meta["group_total"] = weekly["info"].get("groups") if weekly else None
    return fill_template(meta, view)


def render_highs_html(weekly: dict | None, fund: pd.DataFrame | None, links: list[dict] | None, path: str) -> str:
    """The multi-year highs page: stocks that broke above a high set years ago."""
    import highs

    rows = weekly["highs"] if weekly else pd.DataFrame()
    view = pd.DataFrame() if rows.empty else pd.DataFrame({
        **stock_view(rows, "last_close"),
        "oh": rows["old_high"],
        "od": rows["old_date"],
        "yr": rows["years"],
        "oe": rows["open_ended"],
        "hy": rows["history_years"],
        "bd": rows["break_date"],
        "bw": rows["weeks_ago"],
        "bl": rows["live"],
        "ab": rows["above_old"],
        "nhp": rows["new_high"],
        "ofh": rows["off_high"],
        "dp": rows["depth"],
        "dq": rows["matches_tv"].map({True: "OK", False: "Check"}),
        "dqg": rows["atr_gap"],
    }).sort_values("yr", ascending=False)
    meta = {
        **page_meta("highs", links),
        "title": "New Highs After Years",
        "min_market_cap": signals_floor(),
        "highs": {"min_years": highs.MIN_YEARS, "recent_weeks": highs.RECENT_WEEKS},
        **weekly_meta(weekly, empty_weekly_info()),
    }
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta["charts"] = write_charts(path, view, weekly)
    meta["group_total"] = weekly["info"].get("groups") if weekly else None
    return fill_template(meta, view)


def render_support_html(weekly: dict | None, fund: pd.DataFrame | None, links: list[dict] | None, path: str) -> str:
    """The support page: stocks that have pulled back to a support level."""
    import support

    rows = weekly["support"] if weekly else pd.DataFrame()
    view = pd.DataFrame() if rows.empty else pd.DataFrame({
        **stock_view(rows, "last_close"),
        "sk": rows["kinds"],
        "sl": rows["level"],
        "sd": rows["dist_atr"],
        "cf": rows["confluence"],
        "tc": rows["touches"],
        "pb": rows["pullback_pct"],
        "hd": rows["held"],
        **{f"l{k}": rows[f"lvl_{k}"] for k in support.KINDS},
        **{f"d{k}": rows[f"dist_{k}"] for k in support.KINDS},
        "dq": rows["matches_tv"].map({True: "OK", False: "Check"}),
        "dqg": rows["atr_gap"],
    }).sort_values(["cf", "mc"], ascending=False)
    meta = {
        **page_meta("support", links),
        "title": "At Support",
        "min_market_cap": signals_floor(),
        "support": {"near_atr": support.NEAR_ATR, "pullback_atr": support.PULLBACK_ATR,
                    "pullback_weeks": support.PULLBACK_WEEKS},
        **weekly_meta(weekly, empty_weekly_info()),
    }
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta["charts"] = write_charts(path, view, weekly)
    meta["group_total"] = weekly["info"].get("groups") if weekly else None
    return fill_template(meta, view)


def render_fundamentals_html(weekly: dict | None, fund: pd.DataFrame | None, links: list[dict] | None, path: str) -> str:
    """The fundamentals page: stocks in at least one of the Growth, Quality and Fair price lists."""
    import fundamentals

    rows = fund[fund["fn"].notna()] if fund is not None else pd.DataFrame()
    view = pd.DataFrame() if rows.empty else pd.DataFrame({
        **stock_view(rows),
        **{k: rows[k] for k in fundamentals.FIGURES},
        "p5": rows["p5"],
        "qe": rows["qe"],
    }).sort_values("mc", ascending=False)
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta = {
        **page_meta("fundamentals", links),
        "title": "Fundamentals",
        "min_market_cap": signals_floor(),
        "weekly_floor": signals_floor(),
        "fund": {"rules": fundamentals.rules(), "outlook": fundamentals.outlook_rule(),
                 "peak": {"ratio": fundamentals.PEAK_EPS_RATIO, "years": fundamentals.AVERAGE_YEARS}, "checked": 0 if fund is None else len(fund)},
        "charts": write_charts(path, view, weekly),
        "group_total": weekly["info"].get("groups") if weekly else None,
    }
    return fill_template(meta, view)


def render_breakouts_html(weekly: dict | None, fund: pd.DataFrame | None, links: list[dict] | None, path: str) -> str:
    """The breakouts page: stocks whose weekly close has just come out of a chart pattern."""
    import breakouts

    rows = weekly["breakouts"] if weekly else pd.DataFrame()
    view = pd.DataFrame() if rows.empty else pd.DataFrame({
        **stock_view(rows, "last_close"),
        "bk": rows["pattern"],
        "kd": rows["kind"],
        "bkw": rows["weeks_ago"],
        "bl": rows["live"],
        "bkp": rows["pivot"],
        "bka": rows["above"],
        "bkn": rows["weeks"],
        "bkd": rows["depth"],
        "rv": rows["vol_ratio"],
        "ln": rows["draw"],
        "dq": rows["matches_tv"].map({True: "OK", False: "Check"}),
        "dqg": rows["atr_gap"],
    })
    meta = {
        **page_meta("breakouts", links),
        "title": "Fresh Breakouts",
        "min_market_cap": signals_floor(),
        "breakouts": {"recent_weeks": breakouts.RECENT_WEEKS, "min_weeks": breakouts.WINDOWS[-1],
                      "max_weeks": breakouts.WINDOWS[0], "clear_atr": breakouts.CLEAR_ATR},
        **weekly_meta(weekly, empty_weekly_info()),
    }
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta["charts"] = write_charts(path, view, weekly)
    meta["group_total"] = weekly["info"].get("groups") if weekly else None
    return fill_template(meta, view)


def signals_floor() -> float:
    import signals

    return signals.WEEKLY_MIN_MARKET_CAP


def empty_weekly_info() -> dict:
    return {"universe": 0, "checked": 0, "min_market_cap": signals_floor(), "spx_50w": None}


def render_html(df: pd.DataFrame, min_market_cap: float | None, spx: dict,
                links: list[dict] | None = None, weekly: dict | None = None,
                fund: pd.DataFrame | None = None, path: str = "results.html") -> str:
    """Self-contained dark/light table view of the screen (50 rows per page, sortable, filterable)."""
    geared = df["leveraged_flag"].isin(["Leveraged", "Inverse"])
    gearing = (df["leveraged_flag"].fillna("") + " " + df["leverage_ratio"].fillna("")).str.strip()
    view = pd.DataFrame(
        {
            "t": df["ticker"],
            "ex": df["exchange"],
            "co": df["description"].fillna(df["name"]),
            "se": df["sector"],
            "in": df["industry"],
            "ct": df["country"],
            "mc": df["market_cap_basic"].where(df["asset_class"] != "etf", df["aum"]),
            "px": df["close"],
            "cur": df["currency"],
            "pf": df["Perf.1M"],
            "hi": (df["price_52_week_high"] / df["close"] - 1.0) * 100.0,
            "s20": (df["close"] / df["SMA20"] - 1.0) * 100.0,
            "s200": (df["close"] / df["SMA200"] - 1.0) * 100.0,
            "vol": df[VOLUME_FIELD],
            "ac": df["asset_class"],
            "fo": df["focus.tr"],
            "lv": gearing.where(geared, None),
            "er": df["expense_ratio"],
            **{f"vs{k[:-1]}": df[f"vs_spx_{k}"] for k in PERIODS},
            "p3": df["Perf.3M"],
            "p6": df["Perf.6M"],
        }
    ).sort_values("pf", ascending=False)
    meta = {
        **page_meta("momentum", links),
        "max_below_high": MAX_PCT_BELOW_52W_HIGH * 100,
        "min_perf": MIN_1M_PERF_PCT,
        "primary_only": PRIMARY_LISTINGS_ONLY,
        "min_market_cap": min_market_cap if min_market_cap is not None else 1e9,
        "spx": spx,
        "weekly_floor": signals_floor() if weekly else None,
    }
    view = with_fundamentals(with_weekly(view, weekly), fund)
    meta["charts"] = write_charts(path, view, weekly)
    meta["group_total"] = weekly["info"].get("groups") if weekly else None
    return fill_template(meta, view)


def icon_links() -> str:
    """Browser-tab icon, inlined so the page stays one file. The PNG is for browsers without SVG icons."""
    links = []
    for name, mime, sizes in (("favicon.png", "image/png", "64x64"), ("favicon.svg", "image/svg+xml", "any")):
        data = base64.b64encode(Path(__file__).with_name(name).read_bytes()).decode()
        links.append(f'<link rel="icon" type="{mime}" sizes="{sizes}" href="data:{mime};base64,{data}">\n')
    return "".join(links)


def wrap_page(fragment: str) -> str:
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        + icon_links()
        + "</head>\n<body>\n"
        + fragment
        + "\n</body>\n</html>\n"
    )


def run_weekly(refresh: bool) -> dict | None:
    """The weekly signals behind the VStop, RS and support pages and the shared columns.
    A failure here (Yahoo down or refusing) still leaves pages saying nothing was checked."""
    import signals

    try:
        return signals.run(SCAN_URL, STOCK_TYPES, refresh=refresh)
    except Exception as exc:  # noqa: BLE001 - the momentum page must still be published
        print(f"warning: no weekly signals: {exc!r}", file=sys.stderr)
        return None


def run_fundamentals() -> pd.DataFrame | None:
    """Fundamental figures and lists. A failure here leaves the other pages without them."""
    import fundamentals

    try:
        fund = fundamentals.run(SCAN_URL, STOCK_TYPES, signals_floor())
    except Exception as exc:  # noqa: BLE001 - the other pages must still be published
        print(f"warning: no fundamentals: {exc!r}", file=sys.stderr)
        return None
    print(f"Fundamentals: {len(fund)} stocks · "
          + " · ".join(f"{label} {int(fund[k].sum())}" for k, label in fundamentals.LISTS.items())
          + f" · outlook for {int(fund['ol'].notna().sum())} · peak profits flag on {int(fund['pk'].sum())}", file=sys.stderr)
    return fund


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--min-market-cap",
        type=float,
        default=None,
        metavar="CAP",
        help="Drop rows whose market_cap_basic is below CAP (and rows with no market cap). "
        "Value is in USD. Example: --min-market-cap 1e9",
    )
    parser.add_argument("--out", default="results.csv", help="Output CSV path (default: results.csv)")
    parser.add_argument(
        "--html",
        default="results.html",
        metavar="PATH",
        help="Also write an interactive table view (default: results.html). The page opens with a "
        "market-cap filter (default $1B, or --min-market-cap) that you can change in the page; "
        "the CSV is never affected by it.",
    )
    parser.add_argument(
        "--vstop-html",
        default="vstop.html",
        metavar="PATH",
        help="Also write the weekly VStop page (default: vstop.html; pass an empty string to skip). "
        "The weekly pages need yfinance; the first run takes several minutes.",
    )
    parser.add_argument(
        "--rs-html",
        default="rs.html",
        metavar="PATH",
        help="Also write the relative strength page: stocks whose weekly RS(50) vs SPX is above zero "
        "(default: rs.html; pass an empty string to skip).",
    )
    parser.add_argument(
        "--support-html",
        default="support.html",
        metavar="PATH",
        help="Also write the support page: stocks that have pulled back to a swing low, an old high, "
        "a rising 50/200-day average or the weekly VStop (default: support.html; empty string to skip).",
    )
    parser.add_argument(
        "--highs-html",
        default="highs.html",
        metavar="PATH",
        help="Also write the multi-year highs page: stocks that broke above a weekly high set 2 or more "
        "years earlier (default: highs.html; empty string to skip).",
    )
    parser.add_argument(
        "--breakouts-html",
        default="breakouts.html",
        metavar="PATH",
        help="Also write the breakouts page: stocks that have just closed out of a range, cup with handle, "
        "channel or triangle (default: breakouts.html; empty string to skip).",
    )
    parser.add_argument(
        "--fundamentals-html",
        default="fundamentals.html",
        metavar="PATH",
        help="Also write the fundamentals page: growth, quality and fairly priced growth stocks "
        "(default: fundamentals.html; empty string to skip).",
    )
    parser.add_argument(
        "--refresh-history",
        action="store_true",
        help="Download every stock's weekly history again instead of using the saved copy.",
    )
    args = parser.parse_args()
    weekly_pages = [(p, f) for p, f in (
        (args.vstop_html, render_vstop_html), (args.rs_html, render_rs_html), (args.support_html, render_support_html),
        (args.highs_html, render_highs_html), (args.breakouts_html, render_breakouts_html),
        (args.fundamentals_html, render_fundamentals_html),
    ) if p]
    links = None
    if args.html and weekly_pages:
        links = [{"id": "momentum", "label": "Momentum", "href": Path(args.html).name}]
        for path, label, page in ((args.vstop_html, "Weekly VStop", "vstop"), (args.rs_html, "RS vs SPX", "rs"),
                                  (args.support_html, "At Support", "support"),
                                  (args.highs_html, "Multi-Year Highs", "highs"),
                                  (args.breakouts_html, "Breakouts", "breakouts"),
                                  (args.fundamentals_html, "Fundamentals", "fundamentals")):
            if path:
                links.append({"id": page, "label": label, "href": Path(path).name})

    print("Querying TradingView global scanner (server-side: 52w-high, Perf.1M, 10-day average volume)...", file=sys.stderr)
    total, raw = fetch_all()
    print(f"  server-side matches: {total}  (fetched {len(raw)} rows)", file=sys.stderr)
    spx, raw = add_vs_spx(raw)

    filtered = apply_client_side_filters(raw, args.min_market_cap)
    out = to_output(filtered[filtered["Perf.1M"] > MIN_1M_PERF_PCT])
    out.to_csv(args.out, index=False)

    weekly = run_weekly(args.refresh_history) if weekly_pages else None
    fund = run_fundamentals() if weekly_pages else None

    if args.html:
        # the HTML view always gets the full screen result so its filters can widen again
        full = apply_client_side_filters(raw, None, etf_sma20=False)
        Path(args.html).write_text(wrap_page(render_html(full, args.min_market_cap, spx, links, weekly, fund, args.html)))
        print(f"wrote {args.html}", file=sys.stderr)
    for path, render in weekly_pages:
        Path(path).write_text(wrap_page(render(weekly, fund, links, path)))
        print(f"wrote {path}", file=sys.stderr)

    stocks = out[out["asset_class"] == "stock"]
    counts = out["asset_class"].value_counts()
    print(f"\n{len(stocks)} stocks, {counts.get('etf', 0)} ETFs and {counts.get('crypto', 0)} crypto pairs "
          "passed all five filters"
          + (f" (min market cap {args.min_market_cap:g}, stocks only)" if args.min_market_cap else "")
          + f" -> wrote {args.out}\n")

    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", lambda v: f"{v:,.4g}"):
        print(stocks.head(20).drop(columns=["asset_class", "aum", "vs_spx_1m"]).to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
