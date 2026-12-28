"""Experiments, patient assignments and outcomes, stored in SQLite.

This is the engine behind the CLI and the HTTP API.
"""

import json
import math
import random
import sqlite3
from datetime import date, timedelta
from typing import Optional

from . import bandit

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    name TEXT PRIMARY KEY,
    prior_alpha REAL NOT NULL,
    prior_beta REAL NOT NULL,
    min_share REAL NOT NULL DEFAULT 0,
    discount REAL NOT NULL DEFAULT 1,
    metric TEXT NOT NULL DEFAULT 'success',
    expected_revenue REAL
);
CREATE TABLE IF NOT EXISTS arms (
    experiment TEXT NOT NULL REFERENCES experiments(name),
    name TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    cost REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (experiment, name)
);
CREATE TABLE IF NOT EXISTS observations (
    experiment TEXT NOT NULL,
    arm TEXT NOT NULL,
    day TEXT NOT NULL,
    successes INTEGER NOT NULL,
    failures INTEGER NOT NULL,
    revenue REAL,
    PRIMARY KEY (experiment, arm, day),
    FOREIGN KEY (experiment, arm) REFERENCES arms(experiment, name)
);
CREATE TABLE IF NOT EXISTS assignments (
    experiment TEXT NOT NULL,
    patient_id TEXT NOT NULL,
    arm TEXT NOT NULL,
    day TEXT NOT NULL,
    detail TEXT NOT NULL,
    success INTEGER,
    outcome_day TEXT,
    revenue REAL,
    PRIMARY KEY (experiment, patient_id),
    FOREIGN KEY (experiment, arm) REFERENCES arms(experiment, name)
);
"""

# Columns added after the first release, for databases created before them.
ADDED_COLUMNS = {
    "experiments": {"metric": "TEXT NOT NULL DEFAULT 'success'", "expected_revenue": "REAL"},
    "arms": {"cost": "REAL NOT NULL DEFAULT 0"},
    "observations": {"revenue": "REAL"},
    "assignments": {"revenue": "REAL"},
}


class EngineError(ValueError):
    """The request is invalid."""


class NotFound(EngineError):
    """The experiment, arm or patient does not exist."""

    pass


def parse_day(value: Optional[str], default: date) -> date:
    """Parse an ISO date.

    Args:
        value: ``YYYY-MM-DD``, or None.
        default: Returned when ``value`` is None.

    Returns:
        The parsed date.

    Raises:
        EngineError: If ``value`` is not a valid date.
    """
    if value is None:
        return default
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise EngineError(f"date must be YYYY-MM-DD: {value!r}") from error


def _check_name(value) -> str:
    """Return ``value`` if it is usable as a name, else raise EngineError."""
    if not isinstance(value, str) or not value.strip() or "/" in value:
        raise EngineError(f"name must be a non-empty string without '/': {value!r}")
    return value


def _check_amount(value, label: str) -> float:
    """Return ``value`` if it is a finite number of at least 0, else raise EngineError."""
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise EngineError(f"{label} must be a number of at least 0")
    return float(value)


def _check_policy(min_share, discount, arm_count: int) -> None:
    """Raise EngineError unless the allocation settings are valid."""
    for value in (min_share, discount):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise EngineError("min_share and discount must be numbers")
    if min_share < 0 or min_share * arm_count > 1 + 1e-9:
        raise EngineError("min_share times the number of arms must be between 0 and 1")
    if not 0 < discount <= 1:
        raise EngineError("discount must be above 0 and at most 1")


class Engine:
    """Experiment engine backed by one SQLite database."""

    def __init__(self, path: str = "opt_engine.db", rng: Optional[random.Random] = None):
        """Open the database, creating tables if needed.

        Args:
            path: SQLite file, or ``:memory:``.
            rng: Random number generator. Pass a seeded one for repeatable results.
        """
        self.db = sqlite3.connect(path, timeout=10)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.rng = rng or random.Random()

    def close(self) -> None:
        """Close the database connection."""
        self.db.close()

    def _migrate(self) -> None:
        """Add columns that an older database does not have."""
        for table, columns in ADDED_COLUMNS.items():
            present = {row[1] for row in self.db.execute(f"PRAGMA table_info({table})")}
            for column, definition in columns.items():
                if column not in present:
                    with self.db:
                        self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    # -- setup -----------------------------------------------------------

    def create_experiment(
        self,
        name: str,
        arms: list[str],
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        min_share: float = 0.0,
        discount: float = 1.0,
        metric: str = "success",
        expected_revenue: Optional[float] = None,
        costs: Optional[dict[str, float]] = None,
    ) -> None:
        """Create an experiment and its arms.

        Args:
            name: Unique experiment name, without ``/``.
            arms: Unique arm names.
            prior_alpha: Alpha of the Beta prior.
            prior_beta: Beta of the Beta prior.
            min_share: Share of each batch reserved for every arm.
            discount: Daily weight applied to older results. 1 never forgets.
            metric: ``success`` maximizes the success rate. ``profit`` maximizes
                revenue minus operating cost per patient.
            expected_revenue: Prior guess of revenue per success. Required for
                ``profit``.
            costs: Operating cost per patient by arm, for ``profit``. Missing arms
                cost 0.

        Raises:
            EngineError: If a value is invalid or the experiment exists.
        """
        _check_name(name)
        if not isinstance(arms, list) or not arms:
            raise EngineError("arms must be a non-empty list")
        for arm in arms:
            _check_name(arm)
        if len(set(arms)) != len(arms):
            raise EngineError("arm names must be unique")
        for value in (prior_alpha, prior_beta):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise EngineError("prior parameters must be positive numbers")
        _check_policy(min_share, discount, len(arms))
        costs = costs or {}
        if metric not in ("success", "profit"):
            raise EngineError("metric must be 'success' or 'profit'")
        if metric == "success" and (costs or expected_revenue is not None):
            raise EngineError("costs and expected_revenue only apply to the profit metric")
        if metric == "profit" and _check_amount(expected_revenue, "expected_revenue") == 0:
            raise EngineError("expected_revenue must be above 0")
        if not isinstance(costs, dict) or set(costs) - set(arms):
            raise EngineError("costs must map arm names to amounts")
        costs = {arm: _check_amount(cost, "cost") for arm, cost in costs.items()}
        try:
            with self.db:
                self.db.execute(
                    "INSERT INTO experiments (name, prior_alpha, prior_beta, min_share, "
                    "discount, metric, expected_revenue) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (name, prior_alpha, prior_beta, min_share, discount, metric, expected_revenue),
                )
                self.db.executemany(
                    "INSERT INTO arms (experiment, name, cost) VALUES (?, ?, ?)",
                    [(name, arm, costs.get(arm, 0.0)) for arm in arms],
                )
        except sqlite3.IntegrityError as error:
            raise EngineError(f"experiment already exists: {name}") from error

    def set_policy(
        self, experiment: str, min_share: Optional[float] = None, discount: Optional[float] = None
    ) -> None:
        """Change the minimum share or the discount.

        Args:
            experiment: Experiment name.
            min_share: New minimum share, or None to keep it.
            discount: New discount, or None to keep it.
        """
        current = self._policy(experiment)
        min_share = current[0] if min_share is None else min_share
        discount = current[1] if discount is None else discount
        _check_policy(min_share, discount, len(self._posteriors(experiment)))
        with self.db:
            self.db.execute(
                "UPDATE experiments SET min_share = ?, discount = ? WHERE name = ?",
                (min_share, discount, experiment),
            )

    def set_cost(self, experiment: str, arm: str, cost: float) -> None:
        """Change an arm's operating cost. It applies from the next allocation.

        Args:
            experiment: A ``profit`` experiment.
            arm: Arm name.
            cost: Cost per patient.
        """
        self._require_arm(experiment, arm)
        if self._metric(experiment)[0] != "profit":
            raise EngineError("costs only apply to the profit metric")
        cost = _check_amount(cost, "cost")
        with self.db:
            self.db.execute(
                "UPDATE arms SET cost = ? WHERE experiment = ? AND name = ?",
                (cost, experiment, arm),
            )

    def add_arm(self, experiment: str, arm: str, cost: Optional[float] = None) -> None:
        """Add an arm, or reactivate a removed one with its history.

        Args:
            experiment: Experiment name.
            arm: Arm name.
            cost: Operating cost per patient, for ``profit`` experiments.
        """
        self._prior(experiment)
        _check_name(arm)
        if cost is not None:
            if self._metric(experiment)[0] != "profit":
                raise EngineError("costs only apply to the profit metric")
            _check_amount(cost, "cost")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO arms (experiment, name) VALUES (?, ?)", (experiment, arm)
            )
            self.db.execute(
                "UPDATE arms SET active = 1 WHERE experiment = ? AND name = ?", (experiment, arm)
            )
        if cost is not None:
            self.set_cost(experiment, arm, cost)

    def remove_arm(self, experiment: str, arm: str) -> None:
        """Stop assigning new patients to an arm. Its history is kept.

        Args:
            experiment: Experiment name.
            arm: Arm name.
        """
        self._require_arm(experiment, arm)
        with self.db:
            self.db.execute(
                "UPDATE arms SET active = 0 WHERE experiment = ? AND name = ?", (experiment, arm)
            )

    # -- data ------------------------------------------------------------

    def record(
        self,
        experiment: str,
        arm: str,
        successes: int,
        failures: int,
        day: Optional[str] = None,
        revenue: Optional[float] = None,
    ) -> None:
        """Set an arm's aggregated results for one day.

        Meant for historical totals without patient ids. Sending the same day again
        replaces it, so retries never count twice.

        Args:
            experiment: Experiment name.
            arm: Arm name.
            successes: Successes that day.
            failures: Failures that day.
            day: ``YYYY-MM-DD``. Defaults to today.
            revenue: Total revenue of those successes, for ``profit`` experiments.
        """
        self._require_arm(experiment, arm)
        for value in (successes, failures):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise EngineError("successes and failures must be non-negative integers")
        revenue = self._check_revenue(experiment, successes > 0, revenue)
        day = parse_day(day, date.today()).isoformat()
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO observations "
                "(experiment, arm, day, successes, failures, revenue) VALUES (?, ?, ?, ?, ?, ?)",
                (experiment, arm, day, successes, failures, revenue),
            )

    # -- allocation ------------------------------------------------------

    def allocate(
        self, experiment: str, patient_ids: list[str], day: Optional[str] = None
    ) -> list[dict]:
        """Assign each patient using their own Thompson draw.

        Only results dated before ``day`` are used, so everyone allocated on one day
        is drawn from the same distributions. A patient keeps their first assignment.

        Args:
            experiment: Experiment name.
            patient_ids: Patients to assign.
            day: Allocation date, ``YYYY-MM-DD``. Defaults to today.

        Returns:
            One assignment per requested id, in the same order.
        """
        day = parse_day(day, date.today()).isoformat()
        if not isinstance(patient_ids, list) or not patient_ids:
            raise EngineError("patient_ids must be a non-empty list")
        for patient_id in patient_ids:
            if not isinstance(patient_id, str) or not patient_id.strip():
                raise EngineError(f"patient id must be a non-empty string: {patient_id!r}")
        arms = self._posteriors(experiment, before=day)
        if not arms:
            raise EngineError(f"experiment has no active arms: {experiment}")
        marks = ",".join("?" * len(patient_ids))
        known = {
            r[0]
            for r in self.db.execute(
                "SELECT patient_id FROM assignments WHERE experiment = ? "
                f"AND patient_id IN ({marks})",
                [experiment] + patient_ids,
            )
        }
        new = [p for p in dict.fromkeys(patient_ids) if p not in known]
        try:
            picks = bandit.assign(arms, len(new), self._policy(experiment)[0], self.rng)
        except ValueError as error:
            raise EngineError(str(error)) from error
        with self.db:
            for patient_id, (arm, samples, _) in zip(new, picks):
                detail = {
                    name: {**p.describe(), "sample": samples[name]} for name, p in arms.items()
                }
                # OR IGNORE: an existing assignment always stands.
                self.db.execute(
                    "INSERT OR IGNORE INTO assignments "
                    "(experiment, patient_id, arm, day, detail) VALUES (?, ?, ?, ?, ?)",
                    (experiment, patient_id, arm, day, json.dumps(detail)),
                )
        return [self.assignment(experiment, patient_id) for patient_id in patient_ids]

    def assignment(self, experiment: str, patient_id: str) -> dict:
        """Look up one patient's assignment.

        Args:
            experiment: Experiment name.
            patient_id: Patient id.

        Returns:
            The arm, date, draws, outcome, revenue and whether the arm is still active.

        Raises:
            NotFound: If the patient has no assignment.
        """
        self._prior(experiment)
        row = self.db.execute(
            """SELECT s.arm, s.day, s.detail, s.success, a.active, s.revenue
               FROM assignments s
               JOIN arms a ON a.experiment = s.experiment AND a.name = s.arm
               WHERE s.experiment = ? AND s.patient_id = ?""",
            (experiment, patient_id),
        ).fetchone()
        if not row:
            raise NotFound(f"patient has no assignment: {patient_id}")
        return {
            "patient_id": patient_id,
            "arm": row[0],
            "date": row[1],
            "arms": json.loads(row[2]),
            "success": None if row[3] is None else bool(row[3]),
            "arm_active": bool(row[4]),
            "revenue": row[5],
        }

    def record_outcome(
        self,
        experiment: str,
        patient_id: str,
        success: bool,
        day: Optional[str] = None,
        revenue: Optional[float] = None,
    ) -> None:
        """Set one patient's result. Sending it again replaces it.

        Args:
            experiment: Experiment name.
            patient_id: An assigned patient.
            success: Whether the intervention worked.
            day: Date the result became final. Defaults to today.
            revenue: Revenue from this patient. Required for a success in a
                ``profit`` experiment.
        """
        assigned = self.assignment(experiment, patient_id)["date"]
        if not isinstance(success, bool):
            raise EngineError("success must be true or false")
        day = parse_day(day, date.today()).isoformat()
        if day < assigned:
            raise EngineError(f"outcome date {day} is before assignment date {assigned}")
        revenue = self._check_revenue(experiment, success, revenue)
        with self.db:
            self.db.execute(
                "UPDATE assignments SET success = ?, outcome_day = ?, revenue = ? "
                "WHERE experiment = ? AND patient_id = ?",
                (int(success), day, revenue, experiment, patient_id),
            )

    # -- reporting -------------------------------------------------------

    def experiments(self) -> list[str]:
        """Return all experiment names, sorted."""
        return [r[0] for r in self.db.execute("SELECT name FROM experiments ORDER BY name")]

    def status(self, experiment: str) -> dict:
        """Summarize what tomorrow's allocation would be based on.

        Args:
            experiment: Experiment name.

        Returns:
            Settings, and for each active arm its counts, posterior, probability of
            being best and expected share of patients. A ``profit`` experiment also
            gives each arm's cost, revenue and expected profit per patient.
        """
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        arms = self._posteriors(experiment, before=tomorrow)
        counts = self._counts(experiment, tomorrow)
        floor, discount = self._policy(experiment)
        best = bandit.probability_best(arms, self.rng) if arms else {}
        metric, _ = self._metric(experiment)
        report = {}
        for name, belief in arms.items():
            days = counts[name]
            conversion = belief.conversion if metric == "profit" else belief
            report[name] = {
                "successes": sum(row[1] for row in days),
                "failures": sum(row[2] for row in days),
                "alpha": conversion.alpha,
                "beta": conversion.beta,
                "mean": conversion.mean,
                "probability_best": best[name],
                "expected_share": floor + max(0.0, 1 - floor * len(arms)) * best[name],
            }
            if metric == "profit":
                report[name].update(
                    cost=belief.cost,
                    revenue_total=sum(row[3] for row in days),
                    revenue_per_success=belief.revenue_mean,
                    profit_per_patient=belief.mean,
                )
        return {
            "experiment": experiment,
            "metric": metric,
            "min_share": floor,
            "discount": discount,
            "arms": report,
        }

    # -- internals -------------------------------------------------------

    def _prior(self, experiment: str):
        """Return ``(prior_alpha, prior_beta)``, or raise NotFound."""
        row = self.db.execute(
            "SELECT prior_alpha, prior_beta FROM experiments WHERE name = ?", (experiment,)
        ).fetchone()
        if not row:
            raise NotFound(f"unknown experiment: {experiment}")
        return row

    def _require_arm(self, experiment: str, arm: str) -> None:
        """Raise NotFound unless the arm exists."""
        self._prior(experiment)
        if not self.db.execute(
            "SELECT 1 FROM arms WHERE experiment = ? AND name = ?", (experiment, arm)
        ).fetchone():
            raise NotFound(f"unknown arm: {arm}")

    def _policy(self, experiment: str):
        """Return ``(min_share, discount)``."""
        self._prior(experiment)
        return self.db.execute(
            "SELECT min_share, discount FROM experiments WHERE name = ?", (experiment,)
        ).fetchone()

    def _metric(self, experiment: str):
        """Return ``(metric, expected_revenue)``."""
        self._prior(experiment)
        return self.db.execute(
            "SELECT metric, expected_revenue FROM experiments WHERE name = ?", (experiment,)
        ).fetchone()

    def _check_revenue(self, experiment: str, success: bool, revenue) -> Optional[float]:
        """Return the revenue to store, or raise EngineError if it does not fit."""
        if self._metric(experiment)[0] != "profit":
            if revenue is not None:
                raise EngineError("revenue only applies to the profit metric")
            return None
        if not success:
            if revenue not in (None, 0):
                raise EngineError("a failure cannot have revenue")
            return None
        if revenue is None:
            raise EngineError("a success needs its revenue in a profit experiment")
        return _check_amount(revenue, "revenue")

    def _posteriors(self, experiment: str, before: Optional[str] = None) -> dict:
        """Build each active arm's belief from results before a date.

        With a discount below 1, a result weighs ``discount ** age``, where age is
        counted in days from the day before ``before``.
        """
        before = before or (date.today() + timedelta(days=1)).isoformat()
        prior = self._prior(experiment)
        discount = self._policy(experiment)[1]
        metric, expected_revenue = self._metric(experiment)
        latest = date.fromisoformat(before) - timedelta(days=1)
        totals = {}
        for name, days in self._counts(experiment, before).items():
            totals[name] = [0.0] * 6
            for day, *values in days:
                weight = discount ** (latest - date.fromisoformat(day)).days
                totals[name] = [t + weight * v for t, v in zip(totals[name], values)]
        conversions = {name: bandit.posterior(t[0], t[1], *prior) for name, t in totals.items()}
        if metric != "profit":
            return conversions
        # One shape for all arms, from patient-level amounts only.
        shape = bandit.revenue_shape(*(sum(t[i] for t in totals.values()) for i in (3, 4, 5)))
        costs = dict(
            self.db.execute("SELECT name, cost FROM arms WHERE experiment = ?", (experiment,))
        )
        return {
            name: bandit.profit_belief(
                conversions[name], t[0], t[2], shape, expected_revenue, costs[name]
            )
            for name, t in totals.items()
        }

    def _counts(self, experiment: str, before: str) -> dict[str, list]:
        """Return daily result rows for every active arm.

        Each row is ``(day, successes, failures, revenue, n, total, total_sq)``,
        where the last three describe patient-level revenue amounts.
        """
        rows = self.db.execute(
            """WITH results AS (
                   SELECT experiment, arm, day, successes, failures,
                          COALESCE(revenue, 0) AS revenue, 0 AS n, 0 AS total, 0 AS total_sq
                   FROM observations
                   UNION ALL
                   SELECT experiment, arm, outcome_day, success, 1 - success,
                          COALESCE(revenue, 0), revenue IS NOT NULL,
                          COALESCE(revenue, 0), COALESCE(revenue * revenue, 0)
                   FROM assignments WHERE success IS NOT NULL
               )
               SELECT a.name, o.day, o.successes, o.failures, o.revenue, o.n, o.total, o.total_sq
               FROM arms a
               LEFT JOIN results o
                 ON o.experiment = a.experiment AND o.arm = a.name AND o.day < ?
               WHERE a.experiment = ? AND a.active = 1
               ORDER BY a.name, o.day""",
            (before, experiment),
        )
        counts = {}
        for name, day, *values in rows:
            days = counts.setdefault(name, [])
            if day is not None:
                days.append((day, *values))
        return counts
