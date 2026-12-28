"""Beta-Bernoulli Thompson sampling.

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
    """Draw one plausible success rate for every arm.

    Args:
        arms: Posterior of each arm, by name.
        rng: Random number generator.

    Returns:
        One draw per arm, by name.
    """
    return {name: rng.betavariate(p.alpha, p.beta) for name, p in arms.items()}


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
