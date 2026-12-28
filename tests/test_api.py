"""Tests for the HTTP API."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from opt_engine.api import make_server


class ApiTest(unittest.TestCase):
    """A real server on a free local port."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.server = make_server(str(Path(self.dir.name) / "t.db"), 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def call(self, method, path, body=None, content_type="application/json"):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.server.server_port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": content_type},
            method=method,
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def test_full_cycle(self):
        self.assertEqual(
            self.call("POST", "/experiments", {"name": "e", "arms": ["a", "b"]})[0], 201
        )
        self.assertEqual(
            self.call(
                "PUT",
                "/experiments/e/observations",
                {"arm": "a", "successes": 8, "failures": 2, "date": "2026-01-01"},
            )[0],
            200,
        )
        code, body = self.call(
            "POST",
            "/experiments/e/allocations",
            {"patient_ids": ["p1", "p2"], "date": "2026-01-02"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(
            self.call("GET", "/experiments/e/allocations/p1")[1], body["allocations"][0]
        )
        self.assertEqual(
            self.call(
                "PUT",
                "/experiments/e/outcomes",
                {"patient_id": "p1", "success": True, "date": "2026-01-03"},
            )[0],
            200,
        )
        self.assertEqual(self.call("GET", "/experiments/nope")[0], 404)
        self.assertEqual(self.call("POST", "/experiments", {"name": "f"})[0], 400)
        self.assertEqual(self.call("POST", "/experiments", {}, "text/plain")[0], 415)


if __name__ == "__main__":
    unittest.main()
