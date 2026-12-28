"""V2 demo, optimizing profit: ``python3 -m opt_engine.demo.revenue``.

Each intervention has an operating cost. The V2 engine maximizes revenue minus
cost, and runs next to V1 (success rate only) on the same simulated patients.
"""

import itertools
import math
import random
from pathlib import Path

from .. import bandit
from . import _web

PAGE = Path(__file__).with_name("dashboard.html")
ARMS = ["A", "B", "C"]  # phone call, reminder pamphlet, dietitian counseling
# The world is set up so that the most successful arm is not the most profitable.
SUCCESS_RATES = [0.40, 0.30, 0.50]
REVENUE_PER_SUCCESS = [200, 200, 200]
DEFAULT_COSTS = [15, 2, 60]
EXPECTED_REVENUE = 150  # the engine's prior guess, deliberately not the truth
SHAPE = 4  # spread of the simulated revenue amounts
FORGET = 0.97  # each day, older results count this much
MAX_DAYS = 365


class Engine:
    """One allocation strategy and what it has observed."""

    def __init__(self, uses_profit: bool, seed: int):
        """Start with no data.

        Args:
            uses_profit: True for V2 (profit), False for V1 (success rate).
            seed: Seed for its random draws.
        """
        self.uses_profit = uses_profit
        self.rng = random.Random(seed)
        # Per arm: successes, failures, revenue, sum of squared revenue amounts.
        self.stats = [[0.0, 0.0, 0.0, 0.0] for _ in ARMS]  # with old results faded
        self.seen = [[0, 0] for _ in ARMS]  # successes, failures as observed
        self.history = []
        self.profit = [0.0]  # cumulative, by day

    def beliefs(self, costs: list) -> dict:
        """Return this strategy's belief about each arm."""
        rates = [bandit.posterior(s, f) for s, f, _, _ in self.stats]
        if not self.uses_profit:
            return dict(zip(ARMS, rates))
        shape = bandit.revenue_shape(*(sum(row[i] for row in self.stats) for i in (0, 2, 3)))
        return {
            name: bandit.profit_belief(rate, row[0], row[2], shape, EXPECTED_REVENUE, cost)
            for name, rate, row, cost in zip(ARMS, rates, self.stats, costs)
        }

    def day(self, patients: list, costs: list, truth: list, min_share: float) -> None:
        """Assign one day of patients and observe them.

        Args:
            patients: ``(luck, size)`` per patient, shared by both strategies.
            costs: Current cost per patient of each arm.
            truth: ``(success_rate, revenue_per_success)`` of each arm.
            min_share: Share reserved for every arm.
        """
        picks = bandit.assign(self.beliefs(costs), len(patients), min_share, self.rng)
        counts = [0, 0, 0]
        profit = 0.0
        self.stats = [[value * FORGET for value in row] for row in self.stats]
        for (name, _, _), (luck, size) in zip(picks, patients):
            arm = ARMS.index(name)
            counts[arm] += 1
            profit -= costs[arm]
            rate, mean_revenue = truth[arm]
            row = self.stats[arm]
            if luck < rate:
                revenue = size * mean_revenue
                profit += revenue
                self.seen[arm][0] += 1
                row[0] += 1
                row[2] += revenue
                row[3] += revenue * revenue
            else:
                self.seen[arm][1] += 1
                row[1] += 1
        self.history.append(counts)
        self.profit.append(self.profit[-1] + profit)


class Simulation:
    """One hidden world, with V2 and V1 side by side."""

    def __init__(self, seed=None):
        """Create a world.

        Args:
            seed: Seed for a repeatable world.
        """
        self.rng = random.Random(seed)
        self.truth = [
            (rate + self.rng.uniform(-0.02, 0.02), revenue * self.rng.uniform(0.95, 1.05))
            for rate, revenue in zip(SUCCESS_RATES, REVENUE_PER_SUCCESS)
        ]
        self.costs = list(DEFAULT_COSTS)
        self.min_share = 0.05
        self.changes = []  # days after which the truth changed
        self.v2 = Engine(True, self.rng.getrandbits(32))
        self.v1 = Engine(False, self.rng.getrandbits(32))

    def step(self, days: int, patients: int, costs: list, min_share: float = 0.05) -> None:
        """Advance both strategies.

        Args:
            days: Days to advance. 0 only applies the settings.
            patients: Patients per day.
            costs: Cost per patient of each arm, from 0 to 1000.
            min_share: Share reserved for every arm: 0, 0.05, 0.1 or 0.2.

        Raises:
            ValueError: If a setting is out of range.
        """
        if not (
            isinstance(days, int)
            and 0 <= days <= MAX_DAYS
            and isinstance(patients, int)
            and 1 <= patients <= 500
            and isinstance(costs, list)
            and len(costs) == len(ARMS)
            and all(isinstance(c, (int, float)) and 0 <= c <= 1000 for c in costs)
            and min_share in (0, 0.05, 0.1, 0.2)
        ):
            raise ValueError("invalid settings")
        self.costs = costs
        self.min_share = min_share
        for _ in range(min(days, MAX_DAYS - len(self.v2.history))):
            today = [
                (self.rng.random(), self.rng.gammavariate(SHAPE, 1 / SHAPE))
                for _ in range(patients)
            ]
            self.v2.day(today, costs, self.truth, min_share)
            self.v1.day(today, costs, self.truth, min_share)

    def change_world(self) -> None:
        """Swap the hidden truth between arms so a different arm earns the most.

        Raises:
            ValueError: If the costs differ so much that no swap changes the winner.
        """

        def winner(truth):
            """Return the index of the most profitable arm."""
            profits = [rate * value - cost for (rate, value), cost in zip(truth, self.costs)]
            return profits.index(max(profits))

        current = winner(self.truth)
        options = [list(p) for p in itertools.permutations(self.truth) if winner(p) != current]
        if not options:
            raise ValueError("with these costs, the same intervention would still earn the most")
        self.truth = self.rng.choice(options)
        self.changes.append(len(self.v2.history))

    def handle(self, action: str, body: dict) -> bool:
        """Apply ``change`` or ``step``. Return False for any other action."""
        if action == "change":
            self.change_world()
        elif action == "step":
            self.step(
                body.get("days"),
                body.get("patients"),
                body.get("costs", self.costs),
                body.get("min_share"),
            )
        else:
            return False
        return True

    def view(self) -> dict:
        """Return everything the page draws, as JSON-friendly data."""
        day = len(self.v2.history)
        beliefs = self.v2.beliefs(self.costs)
        chance = bandit.probability_best(beliefs, random.Random(day), 4000)
        arms = []
        for i, (name, belief) in enumerate(beliefs.items()):
            successes, failures = self.v2.seen[i]
            rate, revenue = self.truth[i]
            arms.append(
                {
                    "chance": chance[name],
                    "successes": successes,
                    "failures": failures,
                    "revenue_per_success": belief.revenue_mean,
                    "profit_per_patient": belief.mean,
                    "true_profit": rate * revenue - self.costs[i],
                    "true_rate": rate,
                }
            )
        return {
            "metric": "profit",
            "day": day,
            "costs": self.costs,
            "min_share": self.min_share,
            "changes": self.changes,
            "arms": arms,
            "curves": _curves(beliefs, random.Random(day)),
            "history": self.v2.history,
            "profit": {"v2": self.v2.profit, "v1": self.v1.profit},
        }


def _curves(beliefs: dict, rng: random.Random, draws: int = 20000, bins: int = 120) -> dict:
    """Approximate each arm's profit density from random draws."""
    samples = [[belief.draw(rng) for _ in range(draws)] for belief in beliefs.values()]
    ordered = sorted(value for arm in samples for value in arm)
    # Trim the extreme tails so one wild early draw does not flatten the chart.
    low, high = ordered[len(ordered) // 200], ordered[-len(ordered) // 200]
    width = (high - low) / bins or 1.0
    curves = []
    for arm in samples:
        counts = [0] * bins
        for value in arm:
            index = math.floor((value - low) / width)
            if 0 <= index < bins:
                counts[index] += 1
        smooth = [sum(counts[max(0, i - 2) : i + 3]) / 5 for i in range(bins)]
        curves.append([c / draws / width for c in smooth])
    return {"x": [low + (i + 0.5) * width for i in range(bins)], "density": curves}


def make_server(port: int):
    """Create the demo server without starting it.

    Args:
        port: Local port. 0 picks a free one.

    Returns:
        The server.
    """
    return _web.make_server(PAGE, Simulation, port)


def main():
    """Start the demo and open it in the browser."""
    _web.serve(make_server, 8300)


if __name__ == "__main__":
    main()
