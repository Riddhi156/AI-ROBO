"""Optional AWS Lambda entry point: Amazon Lex V2 fulfilment using the same advisor code.

Package advisor/, artifacts/snapshot.json, this file and NumPy; handler: cloud.aws_lambda.handler
"""
from advisor import chat


def handler(event, context=None):
    intent = event["sessionState"]["intent"]
    slots = intent.get("slots") or {}

    def slot(name):
        value = (slots.get(name) or {}).get("value") or {}
        return value.get("interpretedValue")

    known = {"get_portfolio", "explain_stock", "performance", "top_picks", "execute_trade", "help"}
    reply = chat.respond(event.get("inputTranscript"),
                         intent=intent["name"] if intent["name"] in known else None,
                         amount=slot("amount"), risk=slot("risk"), ticker=slot("ticker"))
    return {
        "sessionState": {"dialogAction": {"type": "Close"},
                         "intent": {**intent, "state": "Fulfilled"}},
        "messages": [{"contentType": "PlainText", "content": reply[:1000]}],
    }
