"""Tests for the V2 profit demo."""

import unittest

from opt_engine.demo.revenue import DEFAULT_COSTS, Simulation


class RevenueSimulationTest(unittest.TestCase):
    """V2 and V1 on the same patients."""

    def test_v2_earns_more_and_v1_follows_success_rate(self):
        simulation = Simulation(seed=1)
        simulation.step(days=40, patients=50, costs=DEFAULT_COSTS)
        view = simulation.view()
        self.assertGreater(view["v2"]["profit"][-1], view["v1"]["profit"][-1])
        self.assertEqual(max(view["v1"]["history"][-1]), view["v1"]["history"][-1][2])
        self.assertEqual(max(view["v2"]["history"][-1]), view["v2"]["history"][-1][0])

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            Simulation().step(days=1, patients=10, costs=[1, -1, 1])


if __name__ == "__main__":
    unittest.main()
