"""Simple demo in English: ``python3 -m opt_engine.demo``.

Simulated patients have hidden success rates that the engine never sees.
"""

import math
import random
from pathlib import Path

from .. import bandit
from . import _web

PAGE = Path(__file__).with_name("dashboard.html")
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

    def handle(self, action: str, body: dict) -> bool:
        """Apply ``change`` or ``step``. Return False for any other action."""
        if action == "change":
            self.change_world()
        elif action == "step":
            self.step(body.get("days"), body.get("patients"), body.get("min_share"))
        else:
            return False
        return True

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
        arms = [
            {"chance": chance[name], "successes": s, "failures": f, "true_rate": rate}
            for name, (s, f), rate in zip(ARMS, self.seen, self.truth)
        ]
        return {
            "metric": "success",
            "day": len(self.history),
            "arms": arms,
            "curves": {"x": [x / 200 for x in range(1, 200)], "density": curves},
            "history": self.history,
            "changes": self.changes,
            "min_share": self.min_share,
        }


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
    _web.serve(make_server, 8200)


if __name__ == "__main__":
    main()
