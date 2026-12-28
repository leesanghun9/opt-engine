"""JSON HTTP API: ``python3 -m opt_engine.api``.

There is no authentication. It binds to 127.0.0.1 and must not be exposed publicly.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from .service import Engine, EngineError, NotFound


def route(engine: Engine, method: str, parts: list, body: dict):
    """Run the engine call that matches a request.

    Args:
        engine: Open engine.
        method: HTTP method.
        parts: URL path split on ``/``, already unquoted.
        body: Decoded JSON body.

    Returns:
        ``(status_code, payload)``.
    """
    if parts == ["experiments"]:
        if method == "GET":
            return 200, {"experiments": engine.experiments()}
        if method == "POST":
            engine.create_experiment(
                body.get("name"),
                body.get("arms"),
                body.get("prior_alpha", 1.0),
                body.get("prior_beta", 1.0),
                body.get("min_share", 0.0),
                body.get("discount", 1.0),
                body.get("metric", "success"),
                body.get("expected_revenue"),
                body.get("costs"),
            )
            return 201, {"name": body["name"]}
    if len(parts) >= 2 and parts[0] == "experiments":
        name, rest = parts[1], parts[2:]
        if not rest and method == "GET":
            return 200, engine.status(name)
        if rest == ["policy"] and method == "PUT":
            engine.set_policy(name, body.get("min_share"), body.get("discount"))
            return 200, {"ok": True}
        if rest == ["arms"] and method == "POST":
            engine.add_arm(name, body.get("name"), body.get("cost"))
            return 201, {"name": body["name"]}
        if len(rest) == 2 and rest[0] == "arms" and method == "PUT":
            engine.set_cost(name, rest[1], body.get("cost"))
            return 200, {"ok": True}
        if len(rest) == 2 and rest[0] == "arms" and method == "DELETE":
            engine.remove_arm(name, rest[1])
            return 200, {"removed": rest[1]}
        if rest == ["observations"] and method == "PUT":
            engine.record(
                name,
                body.get("arm"),
                body.get("successes"),
                body.get("failures"),
                body.get("date"),
                body.get("revenue"),
            )
            return 200, {"ok": True}
        if rest == ["allocations"] and method == "POST":
            return 200, {
                "allocations": engine.allocate(name, body.get("patient_ids"), body.get("date"))
            }
        if len(rest) == 2 and rest[0] == "allocations" and method == "GET":
            return 200, engine.assignment(name, rest[1])
        if rest == ["outcomes"] and method == "PUT":
            engine.record_outcome(
                name,
                body.get("patient_id"),
                body.get("success"),
                body.get("date"),
                body.get("revenue"),
            )
            return 200, {"ok": True}
    return 404, {"error": "not found"}


def make_server(db: str, port: int) -> ThreadingHTTPServer:
    """Create the API server without starting it.

    Args:
        db: SQLite file.
        port: Local port. 0 picks a free one.

    Returns:
        The server.
    """

    class Handler(BaseHTTPRequestHandler):
        """Turn HTTP requests into engine calls."""

        def _handle(self):
            """Read the request, run it on its own database connection and reply."""
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            try:
                body = {}
                if self.command in ("POST", "PUT"):
                    # Requiring JSON blocks cross-site form posts to localhost.
                    if self.headers.get_content_type() != "application/json":
                        return self._send(415, {"error": "use application/json"})
                    length = int(self.headers.get("Content-Length") or 0)
                    if not 0 <= length <= 1_000_000:
                        return self._send(413, {"error": "body too large"})
                    body = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(body, dict):
                        raise EngineError("body must be a JSON object")
                engine = Engine(db)  # one SQLite connection per request
                try:
                    code, payload = route(engine, self.command, parts, body)
                finally:
                    engine.close()
            except NotFound as error:
                code, payload = 404, {"error": str(error)}
            except ValueError as error:  # EngineError and bad JSON
                code, payload = 400, {"error": str(error)}
            self._send(code, payload)

        def _send(self, code, payload):
            """Send a JSON response."""
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = do_DELETE = _handle

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None) -> None:
    """Parse command line arguments and serve until interrupted."""
    parser = argparse.ArgumentParser(prog="opt_engine.api")
    parser.add_argument("--db", default="opt_engine.db")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    server = make_server(args.db, args.port)
    print(f"listening on http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
