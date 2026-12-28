"""Thompson sampling for success rates (V1) and profit per patient (V2).

Pure functions with no I/O. The CLI, the API, the Snowflake batch job and the demos
all make their decisions here.
"""

import random
from typing import NamedTuple


class Posterior(NamedTuple):
    """Belief about one arm's success rate, as a Beta distribution.

    Attributes:
        alpha: Prior alpha plus (possibly discounted) successes.
        beta: Prior beta plus (possibly discounted) failures.
    """

    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        """Expected success rate."""
        return self.alpha / (self.alpha + self.beta)

    def draw(self, rng: random.Random) -> float:
        """Draw one plausible success rate."""
        return rng.betavariate(self.alpha, self.beta)

    def describe(self) -> dict:
        """Return the parameters, for storing with a decision."""
        return {"alpha": self.alpha, "beta": self.beta}


class ProfitBelief(NamedTuple):
    """Belief about one arm's profit per patient: rate x revenue - cost.

    Revenue per success is Gamma with a fixed ``shape`` and unknown rate, and the
    rate has a Gamma(``value_a``, ``value_b``) posterior.

    Attributes:
        conversion: Belief about the success rate.
        shape: Gamma shape of revenue per success.
        value_a: Posterior Gamma shape of the revenue rate.
        value_b: Posterior Gamma rate of the revenue rate.
        cost: Operating cost per patient assigned to the arm.
    """

    conversion: Posterior
    shape: float
    value_a: float
    value_b: float
    cost: float

    @property
    def revenue_mean(self) -> float:
        """Expected revenue per success."""
        return self.shape * self.value_b / (self.value_a - 1)

    @property
    def mean(self) -> float:
        """Expected profit per patient."""
        return self.conversion.mean * self.revenue_mean - self.cost

    def draw(self, rng: random.Random) -> float:
        """Draw one plausible profit per patient."""
        rate = rng.gammavariate(self.value_a, 1 / self.value_b)
        return self.conversion.draw(rng) * self.shape / rate - self.cost

    def describe(self) -> dict:
        """Return the parameters, for storing with a decision."""
        return {
            **self.conversion.describe(),
            "shape": self.shape,
            "value_a": self.value_a,
            "value_b": self.value_b,
            "cost": self.cost,
        }


def revenue_shape(n: float, total: float, total_sq: float) -> float:
    """Estimate the Gamma shape of revenue per success by the method of moments.

    Args:
        n: Number of observed revenue amounts, pooled over all arms.
        total: Their sum.
        total_sq: Sum of their squares.

    Returns:
        ``mean ** 2 / variance``, limited to 0.5 to 100. 1 with under 10 amounts.
    """
    if n < 10 or total <= 0:
        return 1.0
    mean = total / n
    variance = total_sq / n - mean * mean
    if variance <= mean * mean / 100:
        return 100.0
    return max(0.5, mean * mean / variance)


def profit_belief(
    conversion: Posterior,
    successes: float,
    revenue: float,
    shape: float,
    expected_revenue: float,
    cost: float,
    strength: float = 2.0,
) -> ProfitBelief:
    """Combine a success-rate belief with observed revenue and the arm's cost.

    The prior counts as ``strength`` successes that each earned
    ``expected_revenue``, so the expected revenue per success is
    ``(strength * expected_revenue + revenue) / (strength + successes)``.

    Args:
        conversion: Posterior of the success rate.
        successes: Successes with a known revenue amount.
        revenue: Total revenue of those successes.
        shape: Gamma shape of revenue per success.
        expected_revenue: Prior guess of revenue per success. Must be positive.
        cost: Operating cost per patient.
        strength: Weight of the prior guess.

    Returns:
        The belief about profit per patient.
    """
    value_a = (strength + successes) * shape + 1
    value_b = strength * expected_revenue + revenue
    return ProfitBelief(conversion, shape, value_a, value_b, cost)


def posterior(
    successes: int, failures: int, prior_alpha: float = 1.0, prior_beta: float = 1.0
) -> Posterior:
    """Update a Beta prior with observed results.

    Args:
        successes: Number of successes. May be fractional when discounted.
        failures: Number of failures. May be fractional when discounted.
        prior_alpha: Alpha of the prior. Must be positive.
        prior_beta: Beta of the prior. Must be positive.

    Returns:
        The posterior distribution.
    """
    return Posterior(prior_alpha + successes, prior_beta + failures)


def sample(arms: dict[str, Posterior], rng: random.Random) -> dict[str, float]:
    """Draw one plausible value for every arm.

    Args:
        arms: ``Posterior`` or ``ProfitBelief`` of each arm, by name.
        rng: Random number generator.

    Returns:
        One draw per arm, by name.
    """
    return {name: p.draw(rng) for name, p in arms.items()}


def choose(samples: dict[str, float]) -> str:
    """Pick the arm with the highest draw.

    Args:
        samples: One draw per arm, by name.

    Returns:
        The winning arm's name.
    """
    return max(samples, key=samples.get)


def probability_best(
    arms: dict[str, Posterior], rng: random.Random, draws: int = 10000
) -> dict[str, float]:
    """Estimate how often each arm would win a Thompson draw.

    Args:
        arms: Posterior of each arm, by name.
        rng: Random number generator.
        draws: Number of Monte Carlo draws.

    Returns:
        The share of draws each arm won, by name.
    """
    wins = dict.fromkeys(arms, 0)
    for _ in range(draws):
        wins[choose(sample(arms, rng))] += 1
    return {name: count / draws for name, count in wins.items()}


def assign(
    arms: dict[str, Posterior], n: int, min_share: float, rng: random.Random
) -> list[tuple[str, dict[str, float], bool]]:
    """Assign a batch of patients to arms.

    Every arm first gets ``min_share`` of the batch, at randomly chosen positions.
    Fractions are rounded at random so the average stays exact. Everyone else goes
    to the arm with their own highest draw.

    Args:
        arms: Posterior of each arm, by name.
        n: Number of patients.
        min_share: Share reserved for each arm, from 0 to ``1 / len(arms)``.
        rng: Random number generator.

    Returns:
        One ``(arm, samples, reserved_by_min_share)`` tuple per patient.

    Raises:
        ValueError: If ``min_share`` is out of range.
    """
    if not 0 <= min_share * len(arms) <= 1 + 1e-9:
        raise ValueError("min_share times the number of arms must be between 0 and 1")
    reserved = [None] * n
    if min_share > 0:
        order = list(range(n))
        rng.shuffle(order)
        offset, start = rng.random(), 0
        for index, name in enumerate(arms, 1):
            end = int(min_share * n * index + offset)
            for position in order[start:end]:
                reserved[position] = name
            start = end
    result = []
    for forced in reserved:
        samples = sample(arms, rng)
        result.append((forced or choose(samples), samples, forced is not None))
    return result
