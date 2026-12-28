"""Tests for the V2 profit demo."""

import unittest

from opt_engine.demo.revenue import DEFAULT_COSTS, Simulation


class RevenueSimulationTest(unittest.TestCase):
    """V2 and V1 on the same patients."""

    def test_v2_earns_more_and_v1_follows_success_rate(self):
        simulation = Simulation(seed=1)
        simulation.step(days=40, patients=50, costs=DEFAULT_COSTS)
        view = simulation.view()
        self.assertGreater(view["profit"]["v2"][-1], view["profit"]["v1"][-1])
        self.assertGreater(view["profit"]["v2"][-1], 0)
        self.assertEqual(max(simulation.v1.history[-1]), simulation.v1.history[-1][2])
        self.assertEqual(max(view["history"][-1]), view["history"][-1][0])

    def test_change_world_moves_the_most_profitable_arm(self):
        simulation = Simulation(seed=1)

        def winner():
            profits = [r * v - c for (r, v), c in zip(simulation.truth, simulation.costs)]
            return profits.index(max(profits))

        before = winner()
        simulation.change_world()
        self.assertNotEqual(winner(), before)

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            Simulation().step(days=1, patients=10, costs=[1, -1, 1])


if __name__ == "__main__":
    unittest.main()
