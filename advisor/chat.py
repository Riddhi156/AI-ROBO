"""Turns a chat message (or a Dialogflow intent) into a text answer."""
import re

from advisor import service
from advisor.universe import UNIVERSE

HELP = ("Ask me things like:\n"
        "• Build a moderate portfolio with $10,000\n"
        "• Why NVDA?\n"
        "• What are the top picks?\n"
        "• How has the strategy performed?\n"
        "• Execute a paper trade of $5,000, aggressive")
ALIASES = {"google": "GOOGL", "alphabet": "GOOGL", "facebook": "META", "berkshire": "BRK-B",
           "jp morgan": "JPM", "j&j": "JNJ", "coke": "KO", "t-mobile": "TMUS",
           "exxon": "XOM", "micron": "MU"}
NAMES = {**{name.lower(): t for t, (name, _) in UNIVERSE.items()}, **ALIASES}
# Tickers that are also everyday words only count when typed in capitals.
WORDLIKE = {"v", "ge", "ms", "now", "cat", "ma", "hd", "ko", "gs", "pg", "lin", "dis", "cost"}


def find_ticker(text):
    lower = text.lower()
    for name, ticker in sorted(NAMES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", lower):
            return ticker
    for word in re.findall(r"[A-Za-z]+(?:-[A-Za-z])?", text):
        ticker = word.upper()
        if ticker in UNIVERSE and (word == ticker or word.lower() not in WORDLIKE):
            return ticker
    return None


def find_amount(text):
    m = re.search(r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|m|million)?\b", text, re.I)
    if not m:
        return None
    scale = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}
    return float(m.group(1).replace(",", "")) * scale.get((m.group(2) or "").lower(), 1)


def find_risk(text):
    lower = text.lower()
    for risk, words in {"conservative": ("conservative", "low risk", "safe"),
                        "aggressive": ("aggressive", "high risk"),
                        "moderate": ("moderate", "balanced", "medium")}.items():
        if any(w in lower for w in words):
            return risk
    return None


def detect_intent(text):
    lower = text.lower()
    if re.search(r"\b(execute|trade|buy|rebalance)\b", lower) and not re.search(
            r"\b(why|should)\b", lower):
        return "execute_trade"
    if re.search(r"\b(perform\w*|returns?|sharpe|backtest|drawdown|doing)\b", lower):
        return "performance"
    if re.search(r"\b(top|best|picks?|recommend\w* stocks)\b", lower):
        return "top_picks"
    if re.search(r"\b(portfolio|invest|allocat\w*)\b", lower) or find_amount(text):
        return "get_portfolio"
    if find_ticker(text):
        return "explain_stock"
    return "help"


def _portfolio_text(p):
    lines = [f"{p['risk'].title()} portfolio for ${p['amount']:,.0f} (data to {p['as_of']}):"]
    lines += [f"• {h['ticker']}: {h['weight']:.1%} = ${h['dollars']:,.0f}"
              for h in p["holdings"][:8]]
    if len(p["holdings"]) > 8:
        rest = p["holdings"][8:]
        lines.append(f"• {len(rest)} others: {sum(h['weight'] for h in rest):.1%}")
    lines.append(f"Estimated annual volatility {p['estimated_volatility']:.0%}.")
    return "\n".join(lines)


def _performance_text():
    perf = service.snapshot()["performance"]
    lines = [f"Held-out backtest since {service.snapshot()['test_start'][:4]} "
             "(after trading costs):"]
    for label, periods in perf.items():
        m = periods["test"]
        lines.append(f"• {label}: {m['cagr']:.1%} a year, Sharpe {m['sharpe']:.2f}, "
                     f"worst fall {m['max_drawdown']:.0%}")
    strategy, equal = perf["Strategy"]["test"], perf["Equal-weight 50"]["test"]
    if strategy["sharpe"] < equal["sharpe"]:
        lines.append("Note: simply holding all 50 stocks equally did better for the risk taken.")
    return "\n".join(lines)


def _explain_text(e):
    signals = ", ".join(f"{s['name']} (percentile {s['percentile']})" for s in e["signals"])
    return (f"{e['name']} ({e['ticker']}) ranks {e['rank']} of {e['of']} in the model. "
            f"Price ${e['price']:,.2f}, 1-year return {e['return_1y']:+.0%}.\n"
            f"Where it stands out: {signals}.")


def respond(message="", intent=None, amount=None, risk=None, ticker=None):
    """Answer one turn. Explicit arguments (from Dialogflow) win over text parsing."""
    message = str(message or "")[:500]
    intent = intent or detect_intent(message)
    amount = amount or find_amount(message)
    risk = str(risk or find_risk(message) or "moderate").lower()
    ticker = ticker or find_ticker(message)
    try:
        if intent == "get_portfolio":
            if not amount:
                return "How much would you like to invest? For example: $10,000 moderate."
            text = _portfolio_text(service.portfolio(amount, risk))
        elif intent == "execute_trade":
            if not amount:
                return "How much cash should the paper trade use? For example: trade $5,000."
            result = service.rebalance(risk, cash=service.parse_amount(amount))
            orders = result["orders"]
            text = "\n".join(
                [f"Paper trade done: {len(orders)} simulated {result['risk']} orders "
                 "(no real money moved)."]
                + [f"• {o['side']} {o['shares']} {o['ticker']} @ ${o['price']:,.2f}"
                   for o in orders[:8]]
                + ([f"• and {len(orders) - 8} more"] if len(orders) > 8 else [])
                + [f"Cash left: ${result['cash']:,.2f}"])
        elif intent == "performance":
            text = _performance_text()
        elif intent == "top_picks":
            text = "The model's current top 5:\n" + "\n".join(
                f"{i}. {p['name']} ({p['ticker']})"
                for i, p in enumerate(service.top_picks(5), 1))
        elif intent == "explain_stock":
            if not ticker:
                return "Which company? I cover 50 large US stocks, for example AAPL or NVDA."
            text = _explain_text(service.explain(ticker))
        else:
            return HELP
    except service.InputError as error:
        return str(error)
    return f"{text}\n\n{service.DISCLAIMER}"
