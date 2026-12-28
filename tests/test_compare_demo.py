"""Tests for the comparison demo."""

import json
import threading
import unittest
import urllib.error
import urllib.request

from opt_engine.demo import compare_sim as sim
from opt_engine.demo.compare import make_server

CONFIG = {
    "arms": [
        {"before": 0.45, "after": 0.32},
        {"before": 0.35, "after": 0.43},
        {"before": 0.30, "after": 0.30},
    ],
    "days": 40,
    "patients": 50,
    "change_day": 11,
    "ab_days": 10,
    "min_share": 0.1,
    "discount": 0.97,
    "seed": 1,
}


class SimTest(unittest.TestCase):
    """The simulation rules."""

    def test_every_patient_is_assigned_and_floor_holds(self):
        result = sim.run(CONFIG)
        self.assertEqual(len(result["days"]), 40)
        for day in result["days"]:
            self.assertEqual(sum(day["counts"]), 50)
            self.assertEqual(sum(day["ab_counts"]), 50)
            self.assertGreaterEqual(min(day["counts"]), 5)

    def test_same_seed_same_result(self):
        self.assertEqual(sim.run(CONFIG), sim.run(CONFIG))

    def test_ab_uses_only_the_winner_after_the_test(self):
        result = sim.run(CONFIG)
        for day in result["days"][10:]:
            self.assertEqual(day["ab_counts"][result["ab_winner"]], 50)

    def test_rejects_bad_config(self):
        for change in (
            {"min_share": 0.5},
            {"days": 0},
            {"patients": 1.5},
            {"discount": None},
            {"arms": []},
        ):
            with self.assertRaises(ValueError):
                sim.run(dict(CONFIG, **change))


class DemoServerTest(unittest.TestCase):
    """The page and its endpoint."""

    def test_serves_page_and_simulation(self):
        server = make_server(0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/") as page:
                self.assertIn(b"<title>", page.read())

            def post(body):
                return urllib.request.urlopen(
                    urllib.request.Request(
                        url + "/api/simulate",
                        json.dumps(body).encode(),
                        {"Content-Type": "application/json"},
                    )
                )

            with post(CONFIG) as response:
                self.assertEqual(len(json.load(response)["days"]), 40)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                post({})
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
