"""Plan intervals: Poisson-weighted bootstrap over bridges.

For a fixed plan, each bridge has a benefit sum (0 when untreated). A draw
weights bridges with Poisson(1) and rescales the weighted mean to a total.
The plan and the fitted model stay fixed, so the spread shows which bridges
were sampled, not model error.
"""

from dataclasses import dataclass

import numpy as np

from bridgeplan.bootstrap import DRAWS, LEVEL, SEED, Interval, bootstrap_means
from bridgeplan.options import Options, Plan
from bridgeplan.types import FloatArray


@dataclass(frozen=True)
class PlanIntervals:
    avoided: Interval
    per_dollar: Interval


def scaled(box: Interval, factor: float) -> Interval:
    return Interval(box.estimate * factor, box.lower * factor, box.upper * factor)


def bridge_benefits(options: Options, plan: Plan, n_bridges: int) -> FloatArray:
    return np.bincount(
        options.bridge[plan.chosen],
        weights=options.benefit[plan.chosen],
        minlength=n_bridges,
    ).astype(np.float64)


def plan_intervals(
    options: Options,
    plan: Plan,
    n_bridges: int,
    draws: int = DRAWS,
    seed: int = SEED,
    level: float = LEVEL,
) -> PlanIntervals:
    """Intervals for the plan's avoided total and avoided per dollar."""
    if len(plan.chosen) and options.bridge[plan.chosen].max() >= n_bridges:
        raise ValueError("a chosen option names a bridge beyond n_bridges")
    per_bridge = bridge_benefits(options, plan, n_bridges)
    mean = bootstrap_means(
        {"benefit": per_bridge}, np.arange(n_bridges), draws, seed, level
    )["benefit"]
    total = scaled(mean, float(n_bridges))
    spend = float(options.cost[plan.chosen].sum())
    if spend <= 0:
        return PlanIntervals(total, Interval(0.0, 0.0, 0.0))
    return PlanIntervals(total, scaled(total, 1 / spend))
