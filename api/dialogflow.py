"""POST /api/dialogflow: fulfilment webhook for a Dialogflow ES agent."""
import hmac
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import chat  # noqa: E402
from advisor.web import JsonHandler  # noqa: E402


class handler(JsonHandler):
    def post(self, body):
        secret = os.environ.get("DIALOGFLOW_WEBHOOK_TOKEN")
        if secret and not hmac.compare_digest(
                self.headers.get("X-Webhook-Token", "").encode(), secret.encode()):
            raise PermissionError
        query = body.get("queryResult") or {}
        params = query.get("parameters") or {}
        intent = (query.get("intent") or {}).get("displayName")
        if intent not in {"get_portfolio", "explain_stock", "performance", "top_picks",
                          "execute_trade", "help"}:
            intent = None
        return {"fulfillmentText": chat.respond(
            query.get("queryText"), intent=intent, amount=params.get("amount"),
            risk=params.get("risk"), ticker=params.get("ticker"))}
