"""POST /api/chat for the web widget; GET returns the chat configuration."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import chat  # noqa: E402
from advisor.web import JsonHandler  # noqa: E402


class handler(JsonHandler):
    def get(self, query):
        return {"dialogflow_agent_id": os.environ.get("DIALOGFLOW_AGENT_ID", "")}

    def post(self, body):
        return {"reply": chat.respond(body.get("message"))}
