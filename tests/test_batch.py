"""Tests for the Snowflake batch job, using a fake connection."""

import json
import random
import unittest
from datetime import date

from opt_engine import batch

DAY = date(2026, 1, 10)


class FakeCursor:
    """Answer the queries run_daily makes. SQL syntax is not checked."""

    def __init__(self, patients, fail_on=None):
        """Set the queued patients and an optional statement to fail on."""
        self.patients, self.fail_on = patients, fail_on
        self.statements, self.inserted, self.answer = [], [], []

    def execute(self, sql, params=None):
        self.statements.append(sql.split()[0])
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("boom")
        if "SELECT min_share" in sql:
            self.answer = [(0.05, 1.0, "success", None)]
        elif "SELECT arm, cost FROM ARMS" in sql:
            self.answer = [("a", 0), ("b", 0)]
        elif "SELECT DISTINCT q.patient_id" in sql:
            self.answer = [(p,) for p in self.patients]
        else:
            self.answer = []

    def executemany(self, sql, rows):
        self.inserted += rows

    def fetchone(self):
        return self.answer[0] if self.answer else None

    def fetchall(self):
        return self.answer


class FakeConnection:
    """Hand out the fake cursor."""

    def __init__(self, cursor):
        """Keep the cursor to hand out."""
        self._cursor = cursor

    def cursor(self):
        return self._cursor


class BatchTest(unittest.TestCase):
    """Planning, writing, dry run and rollback."""

    def test_plan_uses_discounted_earlier_results_only(self):
        rows = batch.plan(
            ["a", "b"],
            [("a", date(2026, 1, 8), 8, 4), ("a", DAY, 100, 0)],
            ["p1"],
            DAY,
            0.0,
            0.5,
            random.Random(0),
        )
        belief = json.loads(rows[0][2])["arms"]["a"]
        self.assertEqual((belief["alpha"], belief["beta"]), (5.0, 3.0))

    def test_plan_profit_prefers_the_cheaper_arm(self):
        results = [
            ("cheap", date(2026, 1, 8), 400, 600, 80000, 16000000),
            ("dear", date(2026, 1, 8), 500, 500, 100000, 20000000),
        ]
        rows = batch.plan(
            ["cheap", "dear"],
            results,
            [f"p{i}" for i in range(50)],
            DAY,
            0.0,
            1.0,
            random.Random(0),
            costs={"cheap": 5, "dear": 60},
            expected_revenue=150,
        )
        self.assertEqual({arm for _, arm, _ in rows}, {"cheap"})

    def test_writes_and_commits(self):
        cursor = FakeCursor(["p1", "p2"])
        rows = batch.run_daily(FakeConnection(cursor), "e", DAY)
        self.assertEqual(cursor.inserted, rows)
        self.assertEqual(cursor.statements[-2:], ["MERGE", "COMMIT"])

    def test_dry_run_writes_nothing(self):
        cursor = FakeCursor(["p1"])
        self.assertEqual(len(batch.run_daily(FakeConnection(cursor), "e", DAY, True)), 1)
        self.assertEqual((cursor.inserted, cursor.statements[-1]), ([], "ROLLBACK"))

    def test_rolls_back_on_error(self):
        cursor = FakeCursor(["p1"], fail_on="MERGE INTO")
        with self.assertRaises(RuntimeError):
            batch.run_daily(FakeConnection(cursor), "e", DAY)
        self.assertEqual(cursor.statements[-1], "ROLLBACK")


if __name__ == "__main__":
    unittest.main()
