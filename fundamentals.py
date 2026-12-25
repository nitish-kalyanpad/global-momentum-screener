"""Fundamental screens: Growth, Quality and Growth at a fair price.

Uses TradingView's own figures from the same free scanner, for the stocks the weekly screens
cover: primary listings above a market cap floor with enough 10-day average volume. Growth
rates, margins and returns are in percent. A stock that lacks a figure a list needs can't be
in that list.

Each stock also gets an outlook (Expansionary, Steady or Cautious) from what analysts expect
sales to do in the next quarter against the same quarter a year earlier. It is their forecast,
not what the company's management said.

The scanner only has current figures, so there is no track record for these lists.

Tune any rule with the constants below; the rules shown on the page follow them.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

import history

# Growth: sales and profit rising fast, and the business already profitable
GROWTH_MIN_SALES_Q = 20.0      # latest quarter vs the same quarter a year earlier
GROWTH_MIN_EPS_Q = 25.0        # as above. The quarter's EPS must be positive: a smaller loss isn't growth
GROWTH_MIN_SALES_TTM = 15.0    # last 12 months vs the 12 before
# Quality: high returns and margins, real cash, little debt
QUALITY_MIN_ROIC = 15.0
QUALITY_MIN_OP_MARGIN = 15.0
QUALITY_MIN_FCF_MARGIN = 10.0
QUALITY_MAX_DEBT_EQUITY = 1.0
QUALITY_SKIP_SECTORS = ("Finance",)  # debt and cash flow mean something else for banks and insurers
# Growth at a fair price
FAIR_MAX_PE = 20.0
FAIR_MIN_EPS_TTM = 15.0
FAIR_MIN_SALES_TTM = 10.0
FAIR_MIN_ROE = 15.0

# Outlook: expected sales growth next quarter, on the year
OUTLOOK_EXPANSIONARY = 10.0    # at least this much
OUTLOOK_CAUTIOUS = 0.0         # below this; anything between is Steady
SAME_FIGURE = 0.05             # sales figures this close (as a share) are the same figure

LISTS = {"gr": "Growth", "qu": "Quality", "fp": "Fair price"}

# page key -> scanner field
FIGURES = {
    "sq": "total_revenue_yoy_growth_fq",
    "st": "total_revenue_yoy_growth_ttm",
    "eq": "earnings_per_share_diluted_yoy_growth_fq",
    "et": "earnings_per_share_diluted_yoy_growth_ttm",
    "om": "operating_margin_ttm",
    "fm": "free_cash_flow_margin_ttm",
    "roic": "return_on_invested_capital",
    "roe": "return_on_equity",
    "de": "debt_to_equity",
    "pe": "price_earnings_ttm",
}
EPS_Q, QUARTER_END, NEXT_REPORT = "earnings_per_share_diluted_fq", "fiscal_period_end_fq", "earnings_release_next_date"
SALES_NEXT, SALES_LATEST = "revenue_forecast_next_fq", "revenue_fq"  # forecast and actual, both in USD
SALES_TOTAL, SALES_HISTORY = "total_revenue_fq", "total_revenue_fq_h"  # USD; past quarters in local currency
STOCK_COLUMNS = ["name", "exchange", "description", "sector", "industry", "country", "currency",
                 "market_cap_basic", "close", history.VOLUME_FIELD, "Perf.1M"]


def rules() -> dict[str, str]:
    """Each list's rules in words, for the page."""
    return {
        "gr": f"latest quarter: sales up {GROWTH_MIN_SALES_Q:g}%+, EPS positive and up {GROWTH_MIN_EPS_Q:g}%+ · "
              f"last 12 months: sales up {GROWTH_MIN_SALES_TTM:g}%+, operating profit positive",
        "qu": f"return on invested capital {QUALITY_MIN_ROIC:g}%+ · operating margin {QUALITY_MIN_OP_MARGIN:g}%+ · "
              f"free cash flow margin {QUALITY_MIN_FCF_MARGIN:g}%+ · debt/equity under {QUALITY_MAX_DEBT_EQUITY:g} · "
              "12-month sales growing · financials left out",
        "fp": f"P/E under {FAIR_MAX_PE:g} · last 12 months: EPS up {FAIR_MIN_EPS_TTM:g}%+, "
              f"sales up {FAIR_MIN_SALES_TTM:g}%+ · return on equity {FAIR_MIN_ROE:g}%+",
    }


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """One true/false column per list. Comparisons with a missing figure are false."""
    f = {k: pd.to_numeric(df[k], errors="coerce") for k in FIGURES}
    eps_q = pd.to_numeric(df[EPS_Q], errors="coerce")
    return pd.DataFrame({
        "gr": (f["sq"] >= GROWTH_MIN_SALES_Q) & (f["eq"] >= GROWTH_MIN_EPS_Q) & (eps_q > 0)
              & (f["st"] >= GROWTH_MIN_SALES_TTM) & (f["om"] > 0),
        # debt/equity below zero means negative equity, not low debt
        "qu": (f["roic"] >= QUALITY_MIN_ROIC) & (f["om"] >= QUALITY_MIN_OP_MARGIN)
              & (f["fm"] >= QUALITY_MIN_FCF_MARGIN) & (f["de"] >= 0) & (f["de"] < QUALITY_MAX_DEBT_EQUITY)
              & (f["st"] > 0) & ~df["sector"].isin(QUALITY_SKIP_SECTORS),
        "fp": (f["pe"] > 0) & (f["pe"] < FAIR_MAX_PE) & (f["et"] >= FAIR_MIN_EPS_TTM)
              & (f["st"] >= FAIR_MIN_SALES_TTM) & (f["roe"] >= FAIR_MIN_ROE),
    }, index=df.index)


def expected_sales_growth(df: pd.DataFrame) -> pd.Series:
    """Next quarter's forecast sales against the same quarter a year earlier, in percent.

    The forecast is in USD but past quarters are in the reporting currency, so both sides are
    taken relative to the latest quarter, which exists in both: (forecast / latest) in USD over
    (a year before the forecast quarter / latest) in local currency. That leaves exchange rates
    out. A stock gets no value when the figures don't line up: the forecast's kind of sales isn't
    total sales (many banks), or the history isn't quarterly."""
    def past(i: int) -> pd.Series:
        return pd.to_numeric(pd.Series([h[i] if isinstance(h, list) and len(h) > i else None
                                        for h in df[SALES_HISTORY]], index=df.index, dtype=object), errors="coerce")

    num = {c: pd.to_numeric(df[c], errors="coerce") for c in (SALES_NEXT, SALES_LATEST, SALES_TOTAL, "sq")}
    latest, year_before_next, year_before_latest = past(0), past(3), past(4)
    usable = (
        (num[SALES_NEXT] > 0) & (latest > 0) & (year_before_next > 0) & (year_before_latest > 0)
        & ((num[SALES_LATEST] / num[SALES_TOTAL] - 1).abs() < SAME_FIGURE)
        & (((latest / year_before_latest - 1) * 100 - num["sq"]).abs() < 1)
    )
    growth = ((num[SALES_NEXT] / num[SALES_LATEST]) * (latest / year_before_next) - 1) * 100
    return growth.where(usable)


def outlook(growth: pd.Series) -> list[str | None]:
    return [None if pd.isna(g) else "Expansionary" if g >= OUTLOOK_EXPANSIONARY
            else "Cautious" if g < OUTLOOK_CAUTIOUS else "Steady" for g in growth]


def outlook_rule() -> str:
    return (f"analysts' sales forecast for the next quarter against a year earlier: Expansionary {OUTLOOK_EXPANSIONARY:g}%+, "
            f"Cautious below {OUTLOOK_CAUTIOUS:g}%, Steady in between")


def _dates(seconds: pd.Series) -> pd.Series:
    days = pd.to_datetime(pd.to_numeric(seconds, errors="coerce"), unit="s").dt.strftime("%Y-%m-%d")
    return days.astype(object).where(days.notna(), None)


def run(scan_url: str, stock_types: dict, min_market_cap: float, now: datetime | None = None) -> pd.DataFrame:
    """Every covered stock with its figures, the lists it is in (`fn`, and `gr`/`qu`/`fp`), its
    next report date (`ne`), its outlook (`ol`, from `ng`) and the end of its latest reported quarter (`qe`)."""
    now = now or datetime.now(timezone.utc)
    columns = [*STOCK_COLUMNS, *FIGURES.values(), EPS_Q, QUARTER_END, NEXT_REPORT,
               SALES_NEXT, SALES_LATEST, SALES_TOTAL, SALES_HISTORY]
    rows: list[list] = []
    while True:
        data = history.scan(scan_url, {
            "markets": [],
            "columns": columns,
            "filter": history.universe_filter(min_market_cap),
            "filter2": stock_types,
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
            "range": [len(rows), len(rows) + 1000],
            "options": {"lang": "en"},
        })
        rows += [[row["s"], *row["d"]] for row in data]
        if len(data) < 1000:
            break
    df = pd.DataFrame(rows, columns=["ticker", *columns]).drop_duplicates("ticker")
    df = df.rename(columns={field: key for key, field in FIGURES.items()})
    df = df.join(classify(df))
    df["fn"] = [" · ".join(LISTS[k] for k, on in zip(LISTS, flags) if on) or None
                for flags in df[list(LISTS)].itertuples(index=False)]
    df["ng"] = expected_sales_growth(df)
    df["ol"] = outlook(df["ng"])
    df["qe"], df["ne"] = _dates(df[QUARTER_END]), _dates(df[NEXT_REPORT])
    # rounded only now, after the rules were applied
    df[[*FIGURES, "ng"]] = df[[*FIGURES, "ng"]].apply(pd.to_numeric, errors="coerce").round(2)
    today = now.strftime("%Y-%m-%d")
    df["ne"] = [d if d and d >= today else None for d in df["ne"]]  # a past date is an outdated estimate
    return df
