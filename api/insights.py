"""GET /api/insights: backtest performance, or one stock with ?ticker=AAPL."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import service  # noqa: E402
from advisor.web import JsonHandler  # noqa: E402


class handler(JsonHandler):
    def get(self, query):
        ticker = query.get("ticker")
        return service.explain(ticker) if ticker else service.overview()
