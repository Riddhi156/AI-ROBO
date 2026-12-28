import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from advisor import chat, service
from advisor.optimizer import PROFILES, optimise
from scripts.dev_server import Router


class Quiet(Router):
    def log_message(self, *args):
        pass


class OptimiserTest(unittest.TestCase):
    def test_weights_respect_constraints(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(20, 20))
        w = optimise(rng.normal(0.1, 0.05, 20), a @ a.T / 100, 5.0, 0.1)
        self.assertAlmostEqual(w.sum(), 1, places=6)
        self.assertTrue((w >= 0).all() and (w <= 0.1 + 1e-6).all())


class ServiceTest(unittest.TestCase):
    def test_every_profile_invests_the_amount(self):
        for risk, config in PROFILES.items():
            p = service.portfolio(10_000, risk)
            self.assertAlmostEqual(sum(h["dollars"] for h in p["holdings"]), 10_000, delta=2)
            self.assertLessEqual(len(p["holdings"]), 25)

    def test_bad_input_is_rejected(self):
        for amount in (None, "abc", -5, "nan", "inf", 1e12):
            with self.assertRaises(service.InputError):
                service.portfolio(amount)
        with self.assertRaises(service.InputError):
            service.portfolio(1000, "yolo")
        with self.assertRaises(service.InputError):
            service.rebalance(cash=1000, holdings={"FAKE": 1})

    def test_rebalance_never_overspends_and_settles(self):
        first = service.rebalance("moderate", cash=10_000)
        self.assertGreaterEqual(first["cash"], 0)
        again = service.rebalance("aggressive", first["cash"], first["holdings"])
        self.assertGreaterEqual(again["cash"], 0)


class ChatTest(unittest.TestCase):
    def test_intents_and_entities(self):
        self.assertEqual(chat.detect_intent("why NVDA?"), "explain_stock")
        self.assertEqual(chat.detect_intent("invest $5,000"), "get_portfolio")
        self.assertEqual(chat.detect_intent("how has it performed"), "performance")
        self.assertEqual(chat.find_amount("invest 5k"), 5000)
        self.assertEqual(chat.find_ticker("tell me about Google"), "GOOGL")
        self.assertIsNone(chat.find_ticker("what can you do now"))

    def test_replies(self):
        self.assertIn("NVIDIA", chat.respond("why NVDA?"))
        self.assertIn("How much", chat.respond("build me a portfolio"))


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, data)) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def test_endpoints(self):
        for path, body in [("/", None), ("/api/insights", None),
                           ("/api/insights?ticker=aapl", None),
                           ("/api/portfolio?amount=5000", None), ("/api/chat", None),
                           ("/api/chat", {"message": "top picks"}),
                           ("/api/trade", {"cash": 5000})]:
            self.assertEqual(self.call(path, body)[0], 200, path)
        self.assertEqual(self.call("/api/portfolio?amount=1")[0], 400)
        self.assertEqual(self.call("/api/trade")[0], 405)
        self.assertEqual(self.call("/api/trade", [1])[0], 400)

    def test_dialogflow_webhook(self):
        status, raw = self.call("/api/dialogflow", {"queryResult": {
            "queryText": "why apple", "intent": {"displayName": "explain_stock"},
            "parameters": {"ticker": "AAPL"}}})
        self.assertEqual(status, 200)
        self.assertIn("Apple", json.loads(raw)["fulfillmentText"])


if __name__ == "__main__":
    unittest.main()
