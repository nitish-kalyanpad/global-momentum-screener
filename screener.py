#!/usr/bin/env python3
"""
Reproduce a TradingView stock screen over the *global* equity universe using
TradingView's free, public scanner endpoint. No paid TradingView plan required.

The same five filters are also run over ETFs and over crypto pairs (spot and perpetual
swaps) as separate asset classes. Each output row carries `asset_class` ("stock", "etf"
or "crypto"); the HTML view opens on stocks and has a switch for the others. Futures and
indices are in none of them.

ETFs are also compared with the S&P 500. `vs_spx_1m` is the ETF's 1-month performance
converted to USD, minus SPX's, in percentage points. The conversion matters: an S&P 500
tracker priced in pounds seems to beat SPX whenever the pound falls. The HTML view can
swap filter 2 for "beats SPX" on ETFs; the CSV always applies filter 2 as written.

Filters (a row must pass ALL five):
  1. Price within 10% of its 52-week high: (price_52_week_high / close) - 1
     is between MIN_PCT_BELOW_52W_HIGH and MAX_PCT_BELOW_52W_HIGH.
  2. 1-month performance  > MIN_1M_PERF_PCT   (Perf.1M is in PERCENT units)
  3. Volume               > MIN_VOLUME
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
MIN_VOLUME = 200_000        # Filter 3: minimum share volume

REQUIRE_ABOVE_SMA20 = True   # Filter 4: close > SMA20
REQUIRE_ABOVE_SMA200 = True  # Filter 5: close > SMA200

# --------------------------------------------------------------------------- #

# Fields pulled from the scanner (names verified against the installed package
# and confirmed to return real values from the live endpoint).
FIELDS = [
    "name",
    "close",
    "volume",
    "price_52_week_high",
    "Perf.1M",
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
            {"left": "volume", "operation": "greater", "right": MIN_VOLUME},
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


def fetch_perf_1m(tickers: list[str]) -> dict[str, float]:
    """1-month performance, in percent, for specific tickers."""
    response = requests.post(
        SCAN_URL,
        json={"markets": [], "symbols": {"tickers": tickers}, "columns": ["Perf.1M"],
              "range": [0, len(tickers)]},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    rows = response.json().get("data") or []
    return {row["s"]: row["d"][0] for row in rows if row["d"][0] is not None}


def add_vs_spx(df: pd.DataFrame) -> tuple[float | None, pd.DataFrame]:
    """Add `vs_spx_1m` to ETF rows: 1-month performance in USD minus SPX's, in points."""
    etf = df["asset_class"] == "etf"
    currency = df.loc[etf, "currency"].replace(MINOR_UNITS)
    pairs = {c: f"FX_IDC:{c}USD" for c in currency.dropna().unique() if c != "USD"}
    perf = fetch_perf_1m([BENCHMARK, *pairs.values()])
    spx = perf.get(BENCHMARK)
    if spx is None:
        print("  warning: no SPX data, so ETFs can't be compared with it", file=sys.stderr)
        return None, df.assign(vs_spx_1m=float("nan"))

    fx = {"USD": 0.0, **{c: perf[pair] for c, pair in pairs.items() if pair in perf}}
    local = df.loc[etf, "Perf.1M"].astype(float)
    in_usd = ((1 + local / 100) * (1 + currency.map(fx).astype(float) / 100) - 1) * 100
    return spx, df.assign(vs_spx_1m=in_usd - spx)  # other rows, and unknown currencies, get NaN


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


def apply_client_side_filters(df: pd.DataFrame, min_market_cap: float | None) -> pd.DataFrame:
    df = df.copy()

    # Filters 4 & 5: close above the moving averages (SMA values come from TV).
    # Rows with a null SMA cannot satisfy "close > SMA", so they are excluded.
    if REQUIRE_ABOVE_SMA20:
        df = df[df["close"] > df["SMA20"]]
    if REQUIRE_ABOVE_SMA200:
        df = df[df["close"] > df["SMA200"]]

    # Filter 2 for ETFs, which arrive without it. ETFs that beat SPX are kept too, for
    # the HTML view's "beats SPX" setting; main() leaves them out of the CSV.
    df = df[(df["Perf.1M"] > MIN_1M_PERF_PCT) | (df["vs_spx_1m"] > 0)]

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
    payload = '{"meta": %s, "rows": %s}' % (json.dumps(meta), view.to_json(orient="records"))
    payload = payload.replace("</", "<\\/")  # keep the JSON from closing the <script> tag
    return VIEW_TEMPLATE.read_text().replace("__DATA__", payload)


def render_vstop_html(flips: pd.DataFrame, info: dict, links: list[dict] | None) -> str:
    """The weekly VStop page: stocks whose weekly Volatility Stop just turned up."""
    if flips.empty:
        view = pd.DataFrame()
    else:
        view = pd.DataFrame(
            {
                "t": flips["ticker"],
                "ex": flips["exchange"],
                "co": flips["description"].fillna(flips["name"]),
                "se": flips["sector"],
                "in": flips["industry"],
                "ct": flips["country"],
                "mc": flips["market_cap_basic"],
                "px": flips["last_close"],
                "cur": flips["currency"],
                "pf": flips["Perf.1M"],
                "vol": flips["volume"],
                "ac": "stock",
                "wk": flips["week"],
                "vst": flips["vstop"],
                "vsd": flips["vs_vstop"],
                "fw": flips["flip_week_pct"],
                "wb": flips["weeks_below"],
                "dq": flips["matches_tv"].map({True: "OK", False: "Check"}),
                "dqg": flips["atr_gap"],
            }
        ).sort_values("mc", ascending=False)
    meta = {
        **page_meta("vstop", links),
        "title": "Weekly VStop Turned Up",
        "min_market_cap": info["min_market_cap"],
        "vstop": info,
    }
    return fill_template(meta, view)


def render_rs_html(rows: pd.DataFrame, info: dict, links: list[dict] | None) -> str:
    """The relative strength page: stocks beating the S&P 500 over the last 50 weeks."""
    if rows.empty:
        view = pd.DataFrame()
    else:
        view = pd.DataFrame(
            {
                "t": rows["ticker"],
                "ex": rows["exchange"],
                "co": rows["description"].fillna(rows["name"]),
                "se": rows["sector"],
                "in": rows["industry"],
                "ct": rows["country"],
                "mc": rows["market_cap_basic"],
                "px": rows["last_close"],
                "cur": rows["currency"],
                "pf": rows["Perf.1M"],
                "vol": rows["volume"],
                "ac": "stock",
                "rs": rows["rs"],
                "rsp": rows["rs_prev"],
                "wa": rows["weeks_above"],
                "p50": rows["perf_50w"],
                "nw": rows["crossed"],
                "dq": rows["matches_tv"].map({True: "OK", False: "Check"}),
                "dqg": rows["atr_gap"],
            }
        ).sort_values("rs", ascending=False)
    meta = {
        **page_meta("rs", links),
        "title": "Relative Strength vs SPX",
        "min_market_cap": info["min_market_cap"],
        "rs": info,
    }
    return fill_template(meta, view)


SUPPORT_NAMES = {"sw": "Swing low", "br": "Breakout retest", "ma": "MA", "vs": "VStop"}


def render_support_html(rows: pd.DataFrame, info: dict, links: list[dict] | None) -> str:
    """The support page: stocks that have pulled back to a support level."""
    if rows.empty:
        view = pd.DataFrame()
    else:
        def kinds(r) -> str:
            names = []
            for k, label in SUPPORT_NAMES.items():
                if pd.notna(r[f"lvl_{k}"]):
                    if k == "sw" and r["touches"]:
                        label += f" ×{int(r['touches'])}"
                    if k == "ma" and r["ma_name"]:
                        label = r["ma_name"]
                    names.append(label)
            return " · ".join(names)

        view = pd.DataFrame(
            {
                "t": rows["ticker"],
                "ex": rows["exchange"],
                "co": rows["description"].fillna(rows["name"]),
                "se": rows["sector"],
                "in": rows["industry"],
                "ct": rows["country"],
                "mc": rows["market_cap_basic"],
                "px": rows["last_close"],
                "cur": rows["currency"],
                "pf": rows["Perf.1M"],
                "vol": rows["volume"],
                "ac": "stock",
                "sk": rows.apply(kinds, axis=1),
                "sl": rows["level"],
                "sd": rows["dist_atr"],
                "cf": rows["confluence"],
                "tc": rows["touches"],
                "pb": rows["pullback_pct"],
                "hd": rows["held"],
                **{f"l{k}": rows[f"lvl_{k}"] for k in SUPPORT_NAMES},
                **{f"d{k}": rows[f"dist_{k}"] for k in SUPPORT_NAMES},
                "dq": rows["matches_tv"].map({True: "OK", False: "Check"}),
                "dqg": rows["atr_gap"],
            }
        ).sort_values(["cf", "mc"], ascending=False)
    meta = {
        **page_meta("support", links),
        "title": "At Support",
        "min_market_cap": info["min_market_cap"],
        "support": info,
    }
    return fill_template(meta, view)


def render_html(df: pd.DataFrame, min_market_cap: float | None, spx: float | None,
                links: list[dict] | None = None) -> str:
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
            "vol": df["volume"],
            "ac": df["asset_class"],
            "fo": df["focus.tr"],
            "lv": gearing.where(geared, None),
            "er": df["expense_ratio"],
            "vs": df["vs_spx_1m"],
        }
    ).sort_values("pf", ascending=False)
    meta = {
        **page_meta("momentum", links),
        "max_below_high": MAX_PCT_BELOW_52W_HIGH * 100,
        "min_perf": MIN_1M_PERF_PCT,
        "min_market_cap": min_market_cap if min_market_cap is not None else 1e9,
        "spx_1m": spx,
    }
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


def write_weekly_pages(vstop_path: str, rs_path: str, support_path: str, links: list[dict] | None) -> None:
    """The VStop, relative strength and support pages, from one download of weekly bars.

    A failure here (Yahoo down or refusing) still leaves pages saying nothing was checked.
    """
    import rs
    import support
    import vstop

    empty = {"universe": 0, "checked": 0, "min_market_cap": vstop.VSTOP_MIN_MARKET_CAP}
    try:
        universe, bars, info = vstop.load(SCAN_URL, STOCK_TYPES, extra=(rs.RS_BENCHMARK_YAHOO,))
    except Exception as exc:  # noqa: BLE001 - the momentum page must still be published
        print(f"warning: no weekly bars: {exc!r}", file=sys.stderr)
        universe, bars, info = pd.DataFrame(), {}, empty

    if vstop_path:
        try:
            flips, vs_info = vstop.flips_with_meta(universe, bars, info) if bars else (pd.DataFrame(), {})
        except Exception as exc:  # noqa: BLE001
            print(f"warning: VStop page has no data: {exc!r}", file=sys.stderr)
            flips, vs_info = pd.DataFrame(), {}
        vs_info = {**empty, "length": vstop.VSTOP_LENGTH, "multiplier": vstop.VSTOP_MULTIPLIER, **vs_info}
        Path(vstop_path).write_text(wrap_page(render_vstop_html(flips, vs_info, links)))
        print(f"wrote {vstop_path}", file=sys.stderr)

    if rs_path:
        try:
            rows, rs_info = rs.run(SCAN_URL, universe, bars, info) if bars else (pd.DataFrame(), {})
        except Exception as exc:  # noqa: BLE001
            print(f"warning: relative strength page has no data: {exc!r}", file=sys.stderr)
            rows, rs_info = pd.DataFrame(), {}
        rs_info = {**empty, "period": rs.RS_PERIOD, "benchmark": rs.RS_BENCHMARK, "spx_50w": None, **rs_info}
        Path(rs_path).write_text(wrap_page(render_rs_html(rows, rs_info, links)))
        print(f"wrote {rs_path}", file=sys.stderr)

    if support_path:
        try:
            rows, sp_info = support.run(universe, bars, info) if bars else (pd.DataFrame(), {})
        except Exception as exc:  # noqa: BLE001
            print(f"warning: support page has no data: {exc!r}", file=sys.stderr)
            rows, sp_info = pd.DataFrame(), {}
        sp_info = {**empty, "at_support": 0, "counts": {k: 0 for k in support.KINDS},
                   "near_atr": support.NEAR_ATR, "pullback_atr": support.PULLBACK_ATR,
                   "pullback_weeks": support.PULLBACK_WEEKS, **sp_info}
        Path(support_path).write_text(wrap_page(render_support_html(rows, sp_info, links)))
        print(f"wrote {support_path}", file=sys.stderr)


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
        "It needs yfinance and takes a few minutes.",
    )
    parser.add_argument(
        "--rs-html",
        default="rs.html",
        metavar="PATH",
        help="Also write the relative strength page: stocks whose weekly RS(50) vs SPX is above zero "
        "(default: rs.html; pass an empty string to skip). It shares the VStop page's download.",
    )
    parser.add_argument(
        "--support-html",
        default="support.html",
        metavar="PATH",
        help="Also write the support page: stocks that have pulled back to a swing low, an old high, "
        "a rising 50/200-day average or the weekly VStop (default: support.html; empty string to skip).",
    )
    args = parser.parse_args()
    links = None
    if args.html and (args.vstop_html or args.rs_html or args.support_html):
        links = [{"id": "momentum", "label": "Momentum", "href": Path(args.html).name}]
        if args.vstop_html:
            links.append({"id": "vstop", "label": "Weekly VStop", "href": Path(args.vstop_html).name})
        if args.rs_html:
            links.append({"id": "rs", "label": "RS vs SPX", "href": Path(args.rs_html).name})
        if args.support_html:
            links.append({"id": "support", "label": "At Support", "href": Path(args.support_html).name})

    print("Querying TradingView global scanner (server-side: 52w-high, Perf.1M, volume)...", file=sys.stderr)
    total, raw = fetch_all()
    print(f"  server-side matches: {total}  (fetched {len(raw)} rows)", file=sys.stderr)
    spx, raw = add_vs_spx(raw)

    filtered = apply_client_side_filters(raw, args.min_market_cap)
    out = to_output(filtered[filtered["Perf.1M"] > MIN_1M_PERF_PCT])

    out.to_csv(args.out, index=False)
    if args.html:
        # the HTML view always gets the full screen result so its market-cap filter can widen again
        full = apply_client_side_filters(raw, None)
        Path(args.html).write_text(wrap_page(render_html(full, args.min_market_cap, spx, links)))
        print(f"wrote {args.html}", file=sys.stderr)

    if args.vstop_html or args.rs_html or args.support_html:
        write_weekly_pages(args.vstop_html, args.rs_html, args.support_html, links)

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
