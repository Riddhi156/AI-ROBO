"""Download OHLCV and fundamentals, cached in data/.

Fundamentals come from SEC EDGAR when SEC_USER_AGENT is set (the SEC requires a
contact email there), otherwise from Yahoo Finance.
"""
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from advisor.universe import UNIVERSE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START = "2012-01-01"
BENCHMARK = "SPY"
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT")  # e.g. "my-app name@example.com"
# Yahoo gives no filing date, so assume annual figures are public this long after year end.
YAHOO_REPORT_LAG_DAYS = 75
YAHOO_ITEMS = {
    "revenue": ("income_stmt", "Total Revenue"),
    "net_income": ("income_stmt", "Net Income"),
    "assets": ("balance_sheet", "Total Assets"),
    "equity": ("balance_sheet", "Stockholders Equity"),
}

# Each concept lists the XBRL tags companies use for it, most common first.
TAGS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "RevenuesNetOfInterestExpense"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "assets": ["Assets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
}
FLOWS = {"revenue", "net_income"}


def load_prices(refresh=False):
    """Return {field: DataFrame[date x ticker]} of split/dividend adjusted OHLCV."""
    path = DATA / "ohlcv.parquet"
    if refresh or not path.exists():
        raw = yf.download(list(UNIVERSE) + [BENCHMARK], start=START, auto_adjust=True,
                          progress=False, threads=True)
        if raw.empty:
            raise RuntimeError("Yahoo Finance returned no data")
        DATA.mkdir(exist_ok=True)
        raw.to_parquet(path)
    raw = pd.read_parquet(path)
    return {f: raw[f].sort_index() for f in ["Open", "High", "Low", "Close", "Volume"]}


def _annual_rows(facts, concept):
    """Annual values as first reported, so restatements never leak into the past."""
    rows = []
    for rank, tag in enumerate(TAGS[concept]):
        for unit_rows in facts.get(tag, {}).get("units", {}).values():
            for r in unit_rows:
                if r.get("form") not in ("10-K", "10-K/A", "20-F"):
                    continue
                if concept in FLOWS:
                    if "start" not in r:
                        continue
                    days = (pd.Timestamp(r["end"]) - pd.Timestamp(r["start"])).days
                    if not 340 <= days <= 390:
                        continue
                rows.append((concept, r["end"], r["filed"], r["val"], rank))
    return rows


def _sec_fundamentals():
    headers = {"User-Agent": SEC_USER_AGENT}
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers,
                     timeout=30)
    r.raise_for_status()
    ciks = {v["ticker"]: v["cik_str"] for v in r.json().values()}

    frames = []
    for ticker in UNIVERSE:
        if ticker not in ciks:
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{ciks[ticker]:010d}.json"
        resp = requests.get(url, headers=headers, timeout=60)
        time.sleep(0.15)  # stay under SEC's 10 requests/second
        if resp.status_code != 200:
            continue
        facts = resp.json().get("facts", {}).get("us-gaap", {})
        rows = [row for c in TAGS for row in _annual_rows(facts, c)]
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["concept", "end", "filed", "val", "rank"])
        df["end"], df["filed"] = pd.to_datetime(df["end"]), pd.to_datetime(df["filed"])
        df = df.sort_values(["filed", "rank"]).drop_duplicates(["concept", "end"])
        frames.append(df.drop(columns="rank").assign(ticker=ticker))
    return frames


def _yahoo_fundamentals():
    frames = []
    for ticker in UNIVERSE:
        stock = yf.Ticker(ticker)
        statements = {"income_stmt": stock.income_stmt, "balance_sheet": stock.balance_sheet}
        rows = []
        for concept, (statement, item) in YAHOO_ITEMS.items():
            table = statements[statement]
            if item in table.index:
                for end, val in table.loc[item].dropna().items():
                    filed = end + pd.Timedelta(days=YAHOO_REPORT_LAG_DAYS)
                    rows.append((concept, end, filed, float(val), ticker))
        if rows:
            frames.append(pd.DataFrame(rows, columns=["concept", "end", "filed", "val", "ticker"]))
    return frames


def load_fundamentals(refresh=False):
    """Long table [concept, end, filed, val, ticker, source] of annual figures."""
    path = DATA / "fundamentals.parquet"
    if not refresh and path.exists():
        return pd.read_parquet(path)
    source = "SEC EDGAR" if SEC_USER_AGENT else "Yahoo Finance"
    frames = _sec_fundamentals() if SEC_USER_AGENT else _yahoo_fundamentals()
    if not frames:
        raise RuntimeError(f"{source} returned no fundamentals")
    out = pd.concat(frames, ignore_index=True).assign(source=source)
    DATA.mkdir(exist_ok=True)
    out.to_parquet(path)
    return out
