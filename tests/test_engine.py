"""Tests for the engine: posteriors, allocation and outcomes."""

import random
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from opt_engine.service import Engine, EngineError


class EngineTest(unittest.TestCase):
    """Behaviour of the SQLite-backed engine."""

    def setUp(self):
        self.engine = Engine(":memory:", random.Random(0))
        self.engine.create_experiment("exp", ["a", "b", "c"])

    def tearDown(self):
        self.engine.close()

    def test_counts_start_at_zero_with_uniform_prior(self):
        arm = self.engine.status("exp")["arms"]["a"]
        self.assertEqual((arm["successes"], arm["failures"]), (0, 0))
        self.assertEqual((arm["alpha"], arm["beta"]), (1.0, 1.0))

    def test_posterior_update(self):
        self.engine.record("exp", "a", 8, 2, "2026-01-01")
        self.engine.record("exp", "b", 4, 1, "2026-01-01")
        arms = self.engine.status("exp")["arms"]
        self.assertEqual((arms["a"]["alpha"], arms["a"]["beta"]), (9.0, 3.0))
        self.assertEqual((arms["b"]["alpha"], arms["b"]["beta"]), (5.0, 2.0))

    def test_resending_a_day_replaces_it_and_days_add_up(self):
        self.engine.record("exp", "a", 8, 2, "2026-01-01")
        self.engine.record("exp", "a", 8, 2, "2026-01-01")
        self.engine.record("exp", "a", 1, 1, "2026-01-02")
        arm = self.engine.status("exp")["arms"]["a"]
        self.assertEqual((arm["successes"], arm["failures"]), (9, 3))

    def test_each_patient_gets_own_draw_and_arms_split_the_day(self):
        self.engine.record("exp", "a", 8, 2, "2026-01-01")
        self.engine.record("exp", "b", 4, 1, "2026-01-01")
        expected = self.engine.status("exp")["arms"]
        ids = [f"p{i}" for i in range(5000)]
        rows = self.engine.allocate("exp", ids, "2026-01-02")
        for name in "abc":
            share = sum(r["arm"] == name for r in rows) / len(rows)
            self.assertAlmostEqual(share, expected[name]["probability_best"], delta=0.03)
        for row in rows[:50]:
            self.assertEqual(row["arm"], max(row["arms"], key=lambda n: row["arms"][n]["sample"]))

    def test_patient_keeps_first_assignment(self):
        first = self.engine.allocate("exp", ["p1"], "2026-01-01")
        for _ in range(20):
            self.assertEqual(self.engine.allocate("exp", ["p1"], "2026-01-05"), first)

    def test_allocation_uses_only_earlier_days(self):
        self.engine.record("exp", "a", 100, 0, "2026-01-02")
        row = self.engine.allocate("exp", ["p1"], "2026-01-02")[0]
        self.assertEqual(row["arms"]["a"]["alpha"], 1.0)

    def test_outcome_updates_assigned_arm_and_can_be_corrected(self):
        arm = self.engine.allocate("exp", ["p1"], "2026-01-01")[0]["arm"]
        self.engine.record_outcome("exp", "p1", True, "2026-01-02")
        self.engine.record_outcome("exp", "p1", False, "2026-01-02")
        result = self.engine.status("exp")["arms"][arm]
        self.assertEqual((result["successes"], result["failures"]), (0, 1))
        with self.assertRaises(EngineError):
            self.engine.record_outcome("exp", "p1", True, "2025-12-31")
        with self.assertRaises(EngineError):
            self.engine.record_outcome("exp", "nobody", True)

    def test_floor_reserves_a_share_for_losing_arms(self):
        self.engine.set_policy("exp", min_share=0.1)
        self.engine.record("exp", "a", 900, 100, "2026-01-01")
        self.engine.record("exp", "b", 10, 990, "2026-01-01")
        self.engine.record("exp", "c", 10, 990, "2026-01-01")
        rows = self.engine.allocate("exp", [f"p{i}" for i in range(100)], "2026-01-02")
        for name in "bc":
            self.assertEqual(sum(r["arm"] == name for r in rows), 10)
        with self.assertRaises(EngineError):
            self.engine.set_policy("exp", min_share=0.4)

    def test_discount_fades_old_results(self):
        self.engine.set_policy("exp", discount=0.5)
        self.engine.record("exp", "a", 8, 4, "2026-01-01")
        row = self.engine.allocate("exp", ["p1"], "2026-01-04")[0]
        self.assertEqual((row["arms"]["a"]["alpha"], row["arms"]["a"]["beta"]), (3.0, 2.0))

    def test_add_and_remove_arms(self):
        self.engine.add_arm("exp", "d")
        self.engine.remove_arm("exp", "a")
        row = self.engine.allocate("exp", ["p1"])[0]
        self.assertEqual(sorted(row["arms"]), ["b", "c", "d"])

    def test_rejects_bad_input(self):
        for call in (
            lambda: self.engine.record("exp", "a", -1, 0),
            lambda: self.engine.record("exp", "a", 1.5, 0),
            lambda: self.engine.record("exp", "zzz", 1, 0),
            lambda: self.engine.create_experiment("exp", ["a"]),
            lambda: self.engine.create_experiment("x", ["a"], 0, 0),
            lambda: self.engine.allocate("exp", ["p"], "tomorrow"),
            lambda: self.engine.allocate("exp", "p1"),
        ):
            with self.assertRaises(EngineError):
                call()

    def test_shifts_patients_to_best_arm(self):
        rates = {"a": 0.05, "b": 0.10, "c": 0.20}
        world = random.Random(1)
        day = date(2026, 1, 1)
        for n in range(30):
            ids = [f"d{n}-{i}" for i in range(100)]
            rows = self.engine.allocate("exp", ids, day.isoformat())
            for row in rows:
                self.engine.record_outcome(
                    "exp", row["patient_id"], world.random() < rates[row["arm"]], day.isoformat()
                )
            day += timedelta(days=1)
        self.assertGreater(sum(r["arm"] == "c" for r in rows), 80)


class ProfitTest(unittest.TestCase):
    """The profit metric: success rate x revenue - operating cost."""

    def setUp(self):
        self.engine = Engine(":memory:", random.Random(0))
        self.engine.create_experiment(
            "p", ["cheap", "dear"], metric="profit", expected_revenue=150, costs={"dear": 60}
        )

    def tearDown(self):
        self.engine.close()

    def test_picks_profit_over_success_rate(self):
        self.engine.record("p", "cheap", 4000, 6000, "2026-01-01", revenue=800000)
        self.engine.record("p", "dear", 5000, 5000, "2026-01-01", revenue=1000000)
        rows = self.engine.allocate("p", [f"x{i}" for i in range(100)], "2026-01-02")
        self.assertEqual({row["arm"] for row in rows}, {"cheap"})
        arms = self.engine.status("p")["arms"]
        self.assertAlmostEqual(arms["dear"]["profit_per_patient"], 40, delta=1)
        self.engine.set_cost("p", "dear", 0)
        later = self.engine.allocate("p", [f"y{i}" for i in range(100)], "2026-01-03")
        self.assertEqual({row["arm"] for row in later}, {"dear"})

    def test_outcome_revenue_updates_the_estimate(self):
        row = self.engine.allocate("p", ["x"], "2026-01-01")[0]
        self.engine.record_outcome("p", "x", True, "2026-01-02", revenue=450)
        arm = self.engine.status("p")["arms"][row["arm"]]
        self.assertAlmostEqual(arm["revenue_per_success"], (2 * 150 + 450) / 3)

    def test_rejects_missing_or_misplaced_revenue(self):
        self.engine.allocate("p", ["x"], "2026-01-01")
        self.engine.create_experiment("s", ["a"])
        for call in (
            lambda: self.engine.record_outcome("p", "x", True),
            lambda: self.engine.record_outcome("p", "x", False, revenue=5),
            lambda: self.engine.record_outcome("p", "x", True, revenue=-1),
            lambda: self.engine.record("s", "a", 1, 0, revenue=5),
            lambda: self.engine.set_cost("s", "a", 5),
            lambda: self.engine.create_experiment("q", ["a"], metric="profit"),
        ):
            with self.assertRaises(EngineError):
                call()


class MigrationTest(unittest.TestCase):
    """A database from the first release still opens."""

    def test_adds_missing_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "old.db")
            old = sqlite3.connect(path)
            old.executescript(
                "CREATE TABLE experiments (name TEXT PRIMARY KEY, prior_alpha REAL NOT NULL,"
                " prior_beta REAL NOT NULL, min_share REAL NOT NULL DEFAULT 0,"
                " discount REAL NOT NULL DEFAULT 1);"
                "INSERT INTO experiments VALUES ('e', 1, 1, 0, 1);"
                "CREATE TABLE arms (experiment TEXT, name TEXT, active INTEGER DEFAULT 1,"
                " PRIMARY KEY (experiment, name));"
                "INSERT INTO arms (experiment, name) VALUES ('e', 'a');"
            )
            old.commit()
            old.close()
            engine = Engine(path)
            engine.record("e", "a", 1, 0, "2026-01-01")
            self.assertEqual(engine.status("e")["metric"], "success")
            engine.close()


if __name__ == "__main__":
    unittest.main()
