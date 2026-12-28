"""Local stand-in for Vercel: serves public/ and routes /api/<name> to api/<name>.py."""
import importlib.util
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(f"api_{name}", ROOT / "api" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.handler


ROUTES = {f"/api/{p.stem}": load(p.stem) for p in (ROOT / "api").glob("*.py")}


class Router(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "public"), **kwargs)

    def _dispatch(self, verb):
        target = ROUTES.get(urlsplit(self.path).path)
        if target is None:
            return False
        self.__class__ = target  # same socket and headers, api handler's behaviour
        getattr(self, verb)()
        return True

    def do_GET(self):
        if not self._dispatch("do_GET"):
            super().do_GET()

    def do_POST(self):
        if not self._dispatch("do_POST"):
            self.send_error(404)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    print(f"http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Router).serve_forever()
