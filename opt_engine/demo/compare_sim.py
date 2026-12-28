"""Simulation behind the comparison demo.

All strategies face the same patients: each patient has one random number and
succeeds if it is below the true rate of the arm they were given.
"""

import math
import random

from .. import bandit

MAX_WORK = 3_000_000  # days x patients x runs


def _number(config, key, low, high, integer=False):
    """Return ``config[key]`` if it is a number within range, else raise ValueError."""
    value = config.get(key)
    kinds = int if integer else (int, float)
    if (
        not isinstance(value, kinds)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def validate(config: dict) -> dict:
    """Check a scenario sent by the page.

    Args:
        config: Arms, sizes and allocation settings.

    Returns:
        The same config.

    Raises:
        ValueError: If anything is missing or out of range.
    """
    arms = config.get("arms")
    if not isinstance(arms, list) or not 2 <= len(arms) <= 6:
        raise ValueError("arms must list 2 to 6 interventions")
    for arm in arms:
        if not isinstance(arm, dict):
            raise ValueError("each arm must be an object")
        _number(arm, "before", 0, 1)
        _number(arm, "after", 0, 1)
    _number(config, "days", 1, 365, True)
    _number(config, "patients", 1, 1000, True)
    _number(config, "change_day", 1, 366, True)
    _number(config, "ab_days", 1, 365, True)
    _number(config, "min_share", 0, 1 / len(arms))
    _number(config, "discount", 0.5, 1)
    _number(config, "seed", 0, 10**9, True)
    return config


def run(config: dict, detail: bool = True) -> dict:
    """Simulate one scenario.

    Args:
        config: A scenario accepted by :func:`validate`.
        detail: Include the day-by-day series for the charts.

    Returns:
        Daily series, total successes and each strategy's final pick.
    """
    validate(config)
    keys = [str(i) for i in range(len(config["arms"]))]
    patients = config["patients"]
    world = random.Random(config["seed"] * 3)
    engine_rng = random.Random(config["seed"] * 3 + 1)
    report_rng = random.Random(config["seed"] * 3 + 2)  # never affects decisions

    weighted = {k: [0.0, 0.0] for k in keys}  # engine's discounted successes, failures
    ab_seen = {k: [0, 0] for k in keys}  # A/B test successes, patients
    ab_winner = None
    totals = {"engine": 0, "ab": 0, "oracle": 0}
    days = []
    for day in range(1, config["days"] + 1):
        phase = "before" if day < config["change_day"] else "after"
        rates = {k: config["arms"][int(k)][phase] for k in keys}
        luck = [world.random() for _ in range(patients)]
        beliefs = {k: bandit.posterior(*weighted[k]) for k in keys}
        picks = bandit.assign(beliefs, patients, config["min_share"], engine_rng)

        counts = dict.fromkeys(keys, 0)
        results = {k: [0, 0] for k in keys}
        for (arm, _, _), u in zip(picks, luck):
            counts[arm] += 1
            results[arm][0 if u < rates[arm] else 1] += 1

        if day <= config["ab_days"]:
            ab_arms = [keys[(day + i) % len(keys)] for i in range(patients)]
        else:
            ab_arms = [ab_winner] * patients
        ab_counts = dict.fromkeys(keys, 0)
        for arm, u in zip(ab_arms, luck):
            ab_counts[arm] += 1
            success = u < rates[arm]
            totals["ab"] += success
            if day <= config["ab_days"]:
                ab_seen[arm][0] += success
                ab_seen[arm][1] += 1
        if day == config["ab_days"]:
            ab_winner = max(keys, key=lambda k: ab_seen[k][0] / max(ab_seen[k][1], 1))

        best = max(keys, key=rates.get)
        totals["oracle"] += sum(u < rates[best] for u in luck)
        totals["engine"] += sum(results[k][0] for k in keys)
        for k in keys:
            for i in (0, 1):
                weighted[k][i] = weighted[k][i] * config["discount"] + results[k][i]

        if detail:
            chance = bandit.probability_best(beliefs, report_rng, draws=1000)
            days.append(
                {
                    "day": day,
                    "rates": [rates[k] for k in keys],
                    "counts": [counts[k] for k in keys],
                    "ab_counts": [ab_counts[k] for k in keys],
                    "beliefs": [[beliefs[k].alpha, beliefs[k].beta] for k in keys],
                    "chance": [chance[k] for k in keys],
                    "totals": dict(totals),
                    "examples": [
                        {"arm": int(arm), "samples": [s[k] for k in keys], "reserved": reserved}
                        for arm, s, reserved in picks[:6]
                    ],
                }
            )

    final = {k: bandit.posterior(*weighted[k]).mean for k in keys}
    return {
        "days": days,
        "totals": totals,
        "ab_winner": None if ab_winner is None else int(ab_winner),
        "engine_pick": int(max(keys, key=final.get)),
        "true_best": int(best),
    }


def repeat(config: dict, runs: int = 100) -> dict:
    """Run a scenario with many seeds, so one lucky seed cannot mislead.

    Args:
        config: A scenario accepted by :func:`validate`.
        runs: Number of seeds.

    Returns:
        Average successes and how often each strategy found the best arm.

    Raises:
        ValueError: If the scenario is too large to repeat.
    """
    validate(config)
    if config["days"] * config["patients"] * runs > MAX_WORK:
        raise ValueError("too large to repeat: reduce days or patients per day")
    totals = {"engine": 0, "ab": 0, "oracle": 0}
    engine_right = ab_right = ab_finished = engine_ahead = 0
    for offset in range(runs):
        result = run(dict(config, seed=config["seed"] + offset), detail=False)
        for key in totals:
            totals[key] += result["totals"][key]
        engine_right += result["engine_pick"] == result["true_best"]
        ab_finished += result["ab_winner"] is not None
        ab_right += result["ab_winner"] == result["true_best"]
        engine_ahead += result["totals"]["engine"] > result["totals"]["ab"]
    return {
        "runs": runs,
        "average": {k: v / runs for k, v in totals.items()},
        "engine_right": engine_right / runs,
        "ab_right": ab_right / runs if ab_finished else None,
        "engine_ahead": engine_ahead / runs,
    }
