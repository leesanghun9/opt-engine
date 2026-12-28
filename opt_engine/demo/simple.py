"""Simple demo in English: ``python3 -m opt_engine.demo``.

Simulated patients have hidden success rates that the engine never sees.
"""

import argparse
import json
import math
import random
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import bandit

PAGE = Path(__file__).with_name("simple.html")
ARMS = ["A", "B", "C"]
FORGET = 0.97  # each day, older results count this much
MAX_DAYS = 365


class Simulation:
    """One hidden world and the engine learning about it."""

    def __init__(self, seed=None):
        """Create a world with three different success rates.

        Args:
            seed: Seed for a repeatable world.
        """
        self.rng = random.Random(seed)
        # Hidden truth: three different rates, at least 5 points apart.
        self.truth = [r / 100 for r in self.rng.sample(range(20, 56, 5), 3)]
        self.seen = [[0, 0] for _ in ARMS]  # successes, failures (what we observe)
        self.memory = [[0.0, 0.0] for _ in ARMS]  # same, with old results faded
        self.history = []  # patients per arm, per day
        self.changes = []  # days after which the truth changed
        self.min_share = 0.05

    def beliefs(self):
        """Return the engine's current posterior for each arm."""
        return {name: bandit.posterior(*m) for name, m in zip(ARMS, self.memory)}

    def step(self, days, patients, min_share):
        """Allocate and observe patients for some days.

        Args:
            days: Days to advance. 0 only applies the settings.
            patients: Patients per day.
            min_share: Share reserved for every arm: 0, 0.05, 0.1 or 0.2.

        Raises:
            ValueError: If a setting is out of range.
        """
        if not (
            isinstance(days, int)
            and 0 <= days <= MAX_DAYS
            and isinstance(patients, int)
            and 1 <= patients <= 500
            and min_share in (0, 0.05, 0.1, 0.2)
        ):
            raise ValueError("invalid settings")
        self.min_share = min_share
        for _ in range(min(days, MAX_DAYS - len(self.history))):
            counts = [0, 0, 0]
            results = [[0, 0] for _ in ARMS]
            for name, _, _ in bandit.assign(self.beliefs(), patients, min_share, self.rng):
                arm = ARMS.index(name)
                counts[arm] += 1
                results[arm][0 if self.rng.random() < self.truth[arm] else 1] += 1
            for arm in range(3):
                for i in (0, 1):
                    self.seen[arm][i] += results[arm][i]
                    self.memory[arm][i] = self.memory[arm][i] * FORGET + results[arm][i]
            self.history.append(counts)

    def change_world(self):
        """Shuffle the hidden rates so that a different arm is best."""
        best = self.truth.index(max(self.truth))
        while self.truth.index(max(self.truth)) == best:
            self.rng.shuffle(self.truth)
        self.changes.append(len(self.history))

    def view(self):
        """Return everything the page draws, as JSON-friendly data."""
        beliefs = self.beliefs()
        chance = bandit.probability_best(beliefs, random.Random(len(self.history)), 4000)
        curves = []
        for p in beliefs.values():
            scale = math.lgamma(p.alpha + p.beta) - math.lgamma(p.alpha) - math.lgamma(p.beta)
            curves.append(
                [
                    math.exp(
                        scale
                        + (p.alpha - 1) * math.log(x / 200)
                        + (p.beta - 1) * math.log(1 - x / 200)
                    )
                    for x in range(1, 200)
                ]
            )
        return {
            "day": len(self.history),
            "seen": self.seen,
            "truth": self.truth,
            "chance": [chance[a] for a in ARMS],
            "curves": curves,
            "history": self.history,
            "changes": self.changes,
            "min_share": self.min_share,
        }


def make_server(port):
    """Create the demo server without starting it.

    Args:
        port: Local port. 0 picks a free one.

    Returns:
        The server, holding one shared simulation.
    """
    state = {"sim": Simulation()}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        """Serve the page and the three simulation actions."""

        def do_GET(self):
            """Send the page."""
            if self.path != "/":
                return self.reply(404, "text/plain", "not found")
            self.reply(200, "text/html; charset=utf-8", PAGE.read_text(encoding="utf-8"))

        def do_POST(self):
            """Apply ``/new``, ``/change`` or ``/step`` and return the view."""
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
                        state["sim"] = Simulation()
                    elif self.path == "/change":
                        state["sim"].change_world()
                    elif self.path == "/step":
                        state["sim"].step(
                            body.get("days"), body.get("patients"), body.get("min_share")
                        )
                    else:
                        return self.reply(404, "text/plain", "not found")
                    result = state["sim"].view()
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
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    """Start the demo and open it in the browser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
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
