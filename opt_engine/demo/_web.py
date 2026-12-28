"""The small web server shared by the step-by-step demos."""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def make_server(page: Path, new_simulation, port: int) -> ThreadingHTTPServer:
    """Create a demo server without starting it.

    Args:
        page: HTML file to serve at ``/``.
        new_simulation: Returns a fresh simulation with ``view()`` and
            ``handle(action, body)``.
        port: Local port. 0 picks a free one.

    Returns:
        The server, holding one shared simulation.
    """
    state = {"simulation": new_simulation()}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        """Serve the page and the simulation actions."""

        def do_GET(self):
            """Send the page."""
            if self.path != "/":
                return self.reply(404, "text/plain", "not found")
            self.reply(200, "text/html; charset=utf-8", page.read_text(encoding="utf-8"))

        def do_POST(self):
            """Apply ``/new`` or another action and return the view."""
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, "text/plain", "use application/json")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= 10_000:
                    raise ValueError("bad request")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("bad request")
                with lock:
                    if self.path == "/new":
                        state["simulation"] = new_simulation()
                    elif not state["simulation"].handle(self.path.lstrip("/"), body):
                        return self.reply(404, "text/plain", "not found")
                    result = state["simulation"].view()
                self.reply(200, "application/json", json.dumps(result))
            except ValueError as error:
                self.reply(400, "application/json", json.dumps({"error": str(error)}))

        def reply(self, code, content_type, text):
            """Send a complete response."""
            data = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            """Keep the terminal quiet."""

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(make, default_port: int) -> None:
    """Parse the command line, start a demo and open it in the browser.

    Args:
        make: Takes a port and returns a server.
        default_port: Port used without ``--port``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = make(args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"demo running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
