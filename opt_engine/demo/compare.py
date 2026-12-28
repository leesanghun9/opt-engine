"""Comparison demo in Korean: ``python3 -m opt_engine.demo.compare``.

Shows Thompson sampling next to a traditional A/B test on the same simulated patients.
"""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import compare_sim

PAGE = Path(__file__).with_name("compare.html")


class Handler(BaseHTTPRequestHandler):
    """Serve the page and the simulation endpoints."""

    def do_GET(self):
        """Send the page."""
        if self.path != "/":
            return self._send(404, b"not found", "text/plain")
        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        """Run ``/api/simulate`` or ``/api/repeat``."""
        actions = {"/api/simulate": compare_sim.run, "/api/repeat": compare_sim.repeat}
        action = actions.get(self.path)
        if action is None or self.headers.get_content_type() != "application/json":
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 100_000:
                raise ValueError("bad request size")
            config = json.loads(self.rfile.read(length))
            if not isinstance(config, dict):
                raise ValueError("body must be a JSON object")
            self._json(200, action(config))
        except ValueError as error:
            self._json(400, {"error": str(error)})

    def _json(self, code, payload):
        """Send a JSON response."""
        self._send(code, json.dumps(payload).encode(), "application/json")

    def _send(self, code, data, content_type):
        """Send a complete response."""
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        """Keep the terminal quiet."""
        pass


def make_server(port: int) -> ThreadingHTTPServer:
    """Create the demo server without starting it.

    Args:
        port: Local port. 0 picks a free one.

    Returns:
        The server.
    """
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None) -> None:
    """Start the demo and open it in the browser."""
    parser = argparse.ArgumentParser(prog="opt_engine.demo")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    server = make_server(args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"demo running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
