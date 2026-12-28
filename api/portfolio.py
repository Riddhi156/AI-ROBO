"""GET/POST /api/portfolio: optimised portfolio for an amount and risk profile."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import service  # noqa: E402
from advisor.web import JsonHandler  # noqa: E402


class handler(JsonHandler):
    def get(self, query):
        return service.portfolio(query.get("amount"), query.get("risk"))

    post = get
