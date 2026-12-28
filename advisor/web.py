"""Small request/response helpers shared by the api/ functions."""
import json
import logging
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qsl, urlsplit

from advisor.service import InputError

MAX_BODY = 20_000


class JsonHandler(BaseHTTPRequestHandler):
    """Subclasses implement get(query) and/or post(body) returning a JSON-able dict."""

    get = post = None

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _run(self, method, argument):
        if method is None:
            return self._send(405, {"error": "Method not allowed."})
        try:
            self._send(200, method(argument()))
        except PermissionError:
            self._send(401, {"error": "Unauthorised."})
        except InputError as error:
            self._send(400, {"error": str(error)})
        except Exception:
            logging.exception("request failed")
            self._send(500, {"error": "Something went wrong."})

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= MAX_BODY:
                raise InputError("Request body is too large.")
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError as error:
            if isinstance(error, InputError):
                raise
            raise InputError("Body must be valid JSON.") from None
        if not isinstance(body, dict):
            raise InputError("Body must be a JSON object.")
        return body

    def do_GET(self):
        self._run(self.get, lambda: dict(parse_qsl(urlsplit(self.path).query)))

    def do_POST(self):
        self._run(self.post, self._body)
