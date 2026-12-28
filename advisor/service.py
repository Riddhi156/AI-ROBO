"""Portfolio recommendations, insights and paper trades from artifacts/snapshot.json."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from advisor.optimizer import PROFILES, build_portfolio

SNAPSHOT = Path(__file__).resolve().parents[1] / "artifacts" / "snapshot.json"
FEE = 0.001  # 10 bps, matches the backtest
MIN_AMOUNT, MAX_AMOUNT = 100.0, 1e9
DISCLAIMER = ("Educational demo, not investment advice. Trades are simulated; "
              "past backtest results do not predict future returns.")
LABELS = {
    "mom_5": "1-week momentum", "mom_21": "1-month momentum", "mom_63": "3-month momentum",
    "mom_126": "6-month momentum", "mom_252": "1-year momentum",
    "vol_21": "1-month volatility", "vol_63": "3-month volatility", "rsi_14": "RSI (14 day)",
    "px_sma_50": "price vs 50-day average", "sma_50_200": "50 vs 200-day trend",
    "macd": "MACD trend", "volume_z": "recent trading volume", "range_21": "daily price range",
    "roe": "return on equity", "net_margin": "net margin", "equity_ratio": "balance-sheet strength",
    "revenue_growth": "revenue growth", "earnings_growth": "earnings growth",
}


class InputError(ValueError):
    """Bad user input; the message is safe to show."""


@lru_cache(maxsize=1)
def snapshot():
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def parse_amount(value):
    try:
        amount = float(str(value).replace(",", "").replace("$", ""))
    except (TypeError, ValueError):
        raise InputError("Amount must be a number.") from None
    if not math.isfinite(amount) or not MIN_AMOUNT <= amount <= MAX_AMOUNT:
        raise InputError(f"Amount must be between ${MIN_AMOUNT:,.0f} and ${MAX_AMOUNT:,.0f}.")
    return amount


def parse_risk(value):
    risk = str(value or "moderate").strip().lower()
    if risk not in PROFILES:
        raise InputError(f"Risk must be one of: {', '.join(PROFILES)}.")
    return risk


def _ranking():
    stocks = snapshot()["stocks"]
    return sorted(stocks, key=lambda t: -stocks[t]["score"])


def portfolio(amount, risk="moderate"):
    """Optimised long-only portfolio for this amount and risk profile."""
    amount, risk = parse_amount(amount), parse_risk(risk)
    snap = snapshot()
    tickers = snap["tickers"]
    cov = np.array(snap["cov"])
    config = snap["profiles"][risk]
    weights = build_portfolio([snap["stocks"][t]["score"] for t in tickers], cov,
                              config["risk_aversion"], config["max_weight"], config["top_n"])
    holdings = []
    for i in np.argsort(-weights):
        if weights[i] <= 0:
            break
        t, s = tickers[i], snap["stocks"][tickers[i]]
        holdings.append({
            "ticker": t, "name": s["name"], "sector": s["sector"],
            "weight": round(float(weights[i]), 4),
            "dollars": round(float(weights[i]) * amount, 2),
            "price": s["price"],
            "shares": round(float(weights[i]) * amount / s["price"], 4),
        })
    sectors = {}
    for h in holdings:
        sectors[h["sector"]] = round(sectors.get(h["sector"], 0) + h["weight"], 4)
    return {
        "as_of": snap["as_of"], "model": snap["model"], "risk": risk, "amount": amount,
        "holdings": holdings, "sectors": sectors,
        "estimated_volatility": round(float(np.sqrt(weights @ cov @ weights)), 4),
        "backtest": config["test"], "disclaimer": DISCLAIMER,
    }


def rebalance(risk="moderate", cash=0.0, holdings=None):
    """Paper-trade from the current holdings to the target portfolio (no broker involved)."""
    stocks = snapshot()["stocks"]
    holdings = holdings or {}
    if not isinstance(holdings, dict):
        raise InputError("Holdings must map ticker to number of shares.")
    current = {}
    for ticker, shares in holdings.items():
        if ticker not in stocks:
            raise InputError(f"Unknown ticker: {str(ticker)[:10]}")
        try:
            shares = float(shares)
        except (TypeError, ValueError):
            raise InputError(f"Shares for {ticker} must be a number.") from None
        if not math.isfinite(shares) or shares < 0:
            raise InputError(f"Shares for {ticker} must be zero or more.")
        current[ticker] = shares
    try:
        cash = float(cash or 0)
    except (TypeError, ValueError):
        raise InputError("Cash must be a number.") from None
    if not math.isfinite(cash) or cash < 0:
        raise InputError("Cash must be zero or more.")

    equity = cash + sum(n * stocks[t]["price"] for t, n in current.items())
    # Hold back the worst-case fee (selling and rebuying everything) so cash stays positive.
    invested = sum(n * stocks[t]["price"] for t, n in current.items())
    target = portfolio(equity - FEE * (equity + invested) - 1, risk)  # $1 rounding buffer
    wanted = {h["ticker"]: h["shares"] for h in target["holdings"]}

    orders = []
    for t in sorted(set(current) | set(wanted)):
        delta = wanted.get(t, 0.0) - current.get(t, 0.0)
        value = abs(delta) * stocks[t]["price"]
        if value < 1:
            continue
        orders.append({"ticker": t, "side": "BUY" if delta > 0 else "SELL",
                       "shares": round(abs(delta), 4), "price": stocks[t]["price"],
                       "value": round(value, 2), "fee": round(value * FEE, 2),
                       "status": "SIMULATED"})
    orders.sort(key=lambda o: (o["side"] != "SELL", -o["value"]))  # sells fund the buys

    after, cash_after = dict(current), cash
    for o in orders:
        sign = 1 if o["side"] == "BUY" else -1
        after[o["ticker"]] = round(after.get(o["ticker"], 0) + sign * o["shares"], 4)
        cash_after -= sign * o["value"] + o["fee"]
    return {
        "as_of": target["as_of"], "risk": target["risk"], "mode": "paper",
        "orders": orders,
        "holdings": {t: n for t, n in after.items() if n > 1e-4},
        "cash": round(cash_after, 2),
        "disclaimer": DISCLAIMER,
    }


def explain(ticker):
    """Where a stock ranks and which of its signals stand out."""
    snap = snapshot()
    ticker = str(ticker or "").upper().strip()
    if ticker not in snap["stocks"]:
        raise InputError("That ticker is not among the 50 companies covered.")
    s = snap["stocks"][ticker]
    fundamentals = s["fundamentals"]
    notable = sorted(
        (f for f in s["percentiles"]
         if not (f in fundamentals and fundamentals[f] is None)),
        key=lambda f: -abs(s["percentiles"][f] - 50))[:4]
    return {
        "ticker": ticker, **{k: s[k] for k in ("name", "sector", "price", "return_1m",
                                               "return_1y", "volatility")},
        "rank": _ranking().index(ticker) + 1, "of": len(snap["stocks"]),
        "signals": [{"name": LABELS[f], "percentile": s["percentiles"][f]} for f in notable],
        "fundamentals": {LABELS[k]: v for k, v in fundamentals.items() if v is not None},
        "as_of": snap["as_of"],
    }


def top_picks(n=5):
    stocks = snapshot()["stocks"]
    return [{"ticker": t, "name": stocks[t]["name"], "price": stocks[t]["price"]}
            for t in _ranking()[:n]]


def overview():
    """Everything the dashboard needs that does not depend on user input."""
    snap = snapshot()
    keys = ("as_of", "model", "test_start", "performance", "curve", "models", "params",
            "fundamentals_source")
    return {**{k: snap[k] for k in keys}, "top_picks": top_picks(10),
            "universe": [{"ticker": t, "name": s["name"]} for t, s in snap["stocks"].items()],
            "disclaimer": DISCLAIMER}
