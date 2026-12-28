"""Build dialogflow/agent.zip, ready for Dialogflow ES "Restore from ZIP".

Usage: python scripts/build_dialogflow.py https://your-app.vercel.app
"""
import json
import os
import sys
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from advisor.chat import ALIASES  # noqa: E402
from advisor.universe import UNIVERSE  # noqa: E402

# "{name:text}" marks a parameter inside a training phrase.
INTENTS = {
    "get_portfolio": [
        "build a {risk:moderate} portfolio with {amount:10000} dollars",
        "I want to invest {amount:5000}", "allocate {amount:25000} {risk:aggressive}",
        "give me a {risk:conservative} portfolio", "optimise my portfolio", "invest {amount:2000}"],
    "explain_stock": [
        "why {ticker:NVDA}", "tell me about {ticker:Apple}", "how is {ticker:Microsoft} ranked",
        "what do you think of {ticker:Tesla}", "explain {ticker:JPM}"],
    "performance": [
        "how has the strategy performed", "show backtest results", "what is the sharpe ratio",
        "compare returns with the market", "how is my portfolio doing"],
    "top_picks": [
        "what are the top picks", "best stocks right now", "which stocks do you like"],
    "execute_trade": [
        "execute a paper trade of {amount:5000}", "trade {amount:10000} {risk:aggressive}",
        "buy the portfolio with {amount:3000}", "rebalance with {amount:8000}"],
    "help": ["help", "what can you do", "hello", "hi"],
}
TYPES = {"amount": "@sys.number", "risk": "@risk", "ticker": "@ticker"}


def phrase_parts(phrase):
    parts, rest = [], phrase
    while "{" in rest:
        before, rest = rest.split("{", 1)
        inner, rest = rest.split("}", 1)
        name, text = inner.split(":", 1)
        if before:
            parts.append({"text": before, "userDefined": False})
        parts.append({"text": text, "alias": name, "meta": TYPES[name], "userDefined": True})
    if rest:
        parts.append({"text": rest, "userDefined": False})
    return parts


def build(base_url):
    token = os.environ.get("DIALOGFLOW_WEBHOOK_TOKEN")
    headers = {"X-Webhook-Token": token} if token else {}
    files = {
        "package.json": {"version": "1.0.0"},
        "agent.json": {
            "description": "Robo advisor", "language": "en", "defaultTimezone": "Asia/Kolkata",
            "webhook": {"url": f"{base_url.rstrip('/')}/api/dialogflow", "headers": headers,
                        "available": True, "useForDomains": False},
        },
    }
    synonyms = {t: {t, name} for t, (name, _) in UNIVERSE.items()}
    for alias, ticker in ALIASES.items():
        synonyms[ticker].add(alias)
    entities = {
        "ticker": {t: sorted(s) for t, s in synonyms.items()},
        "risk": {"conservative": ["conservative", "low risk", "safe"],
                 "moderate": ["moderate", "balanced", "medium risk"],
                 "aggressive": ["aggressive", "high risk"]},
    }
    for name, entries in entities.items():
        files[f"entities/{name}.json"] = {"name": name, "isOverridable": True, "isEnum": False,
                                          "automatedExpansion": False}
        files[f"entities/{name}_entries_en.json"] = [
            {"value": v, "synonyms": s} for v, s in entries.items()]
    for name, phrases in INTENTS.items():
        used = sorted({p["alias"] for x in phrases for p in phrase_parts(x) if "alias" in p})
        files[f"intents/{name}.json"] = {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, name)), "name": name, "auto": True,
            "webhookUsed": True,
            "responses": [{"parameters": [
                {"name": u, "dataType": TYPES[u], "value": f"${u}", "isList": False}
                for u in used]}],
        }
        files[f"intents/{name}_usersays_en.json"] = [
            {"data": phrase_parts(x), "isTemplate": False} for x in phrases]

    out = ROOT / "dialogflow" / "agent.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, content in files.items():
            z.writestr(path, json.dumps(content, indent=2))
    return out


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "https://YOUR-APP.vercel.app"
    print("Wrote", build(url))
