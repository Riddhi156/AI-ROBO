"""POST /api/trade: simulated (paper) orders from current holdings to the target."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import service  # noqa: E402
from advisor.web import JsonHandler  # noqa: E402


class handler(JsonHandler):
    def post(self, body):
        return service.rebalance(body.get("risk"), body.get("cash"), body.get("holdings"))
