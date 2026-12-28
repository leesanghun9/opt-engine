"""Tests for the simple demo."""

import json
import threading
import unittest
import urllib.request

from opt_engine.demo.simple import Simulation, make_server


class SimulationTest(unittest.TestCase):
    """The hidden world and the daily steps."""

    def test_every_patient_is_counted(self):
        simulation = Simulation(seed=1)
        simulation.step(days=5, patients=40, min_share=0.1)
        self.assertEqual([sum(day) for day in simulation.history], [40] * 5)
        self.assertEqual(sum(map(sum, simulation.seen)), 200)

    def test_change_world_moves_the_best_arm(self):
        simulation = Simulation(seed=1)
        before = simulation.truth.index(max(simulation.truth))
        simulation.change_world()
        self.assertNotEqual(simulation.truth.index(max(simulation.truth)), before)

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            Simulation().step(days=1, patients=0, min_share=0.05)


class ServerTest(unittest.TestCase):
    """The page and its actions."""

    def test_serves_page_and_step(self):
        server = make_server(0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/") as page:
                self.assertIn(b"<title>", page.read())
            body = json.dumps({"days": 2, "patients": 10, "min_share": 0.05}).encode()
            request = urllib.request.Request(
                url + "/step", body, {"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response)["day"], 2)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
