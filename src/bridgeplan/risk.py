from dataclasses import dataclass

import numpy as np

from bridgeplan.types import (
    N_STATES,
    POOR_STATES,
    BridgeTable,
    CohortModel,
    FloatArray,
    MarkovModel,
    Transitions,
)


def pof(
    model: MarkovModel | CohortModel,
    bridges: BridgeTable,
    years: int,
    start_year: int | None = None,
) -> FloatArray:
    """Probability of poor condition (rating 0 to 4), shape (n, years).

    Column t - 1 is plan year t. Plan year t is calendar year
    start_year + t - 1. Without start_year, plan year 1 is the year after
    each bridge's last inspection. A bridge inspected in or after start_year
    is refused.
    """
    if start_year is None:
        wait = np.zeros(len(bridges), dtype=np.int64)
    else:
        wait = start_year - 1 - bridges.year
        if (wait < 0).any():
            raise ValueError("a bridge was inspected in or after start_year")
    steps = model.propagate(bridges, years + int(wait.max(initial=0)))
    poor = steps[:, :, :POOR_STATES].sum(axis=2)
    cols = wait[:, None] + np.arange(years)[None, :]
    out: FloatArray = np.take_along_axis(poor, cols, axis=1)
    return out


MIN_CASES = 500
REPLACE_FALLBACK = 9
REHAB_FALLBACK = 7


@dataclass(frozen=True)
class ActionEffect:
    """Rating distribution right after one action, with its case count."""

    probs: FloatArray
    n_cases: int
    fallback: bool


@dataclass(frozen=True)
class ActionEffects:
    replace: ActionEffect
    rehab: ActionEffect


def effect_of(
    ratings: FloatArray, fallback_rating: int, min_cases: int
) -> ActionEffect:
    n = len(ratings)
    if n < min_cases:
        probs = np.zeros(N_STATES)
        probs[fallback_rating] = 1.0
        return ActionEffect(probs, n, True)
    counts = np.bincount(ratings.astype(np.int64), minlength=N_STATES)
    return ActionEffect(counts / n, n, False)


def action_effects(
    train: Transitions,
    min_cases: int = MIN_CASES,
    last_year: int | None = None,
    replace_fallback: int = REPLACE_FALLBACK,
    rehab_fallback: int = REHAB_FALLBACK,
) -> ActionEffects:
    """Empirical rating after replacement and after rehabilitation.

    Replacement is a change of Item 27 between two inspections, rehabilitation
    a change of Item 106 with Item 27 unchanged. The rating is the one at the
    later inspection. Rows with end_year after last_year are ignored. Below
    min_cases rows an action gets a point mass at replace_fallback (default 9)
    or rehab_fallback (default 7).
    """
    if len(train) and (
        train.end_rating.min() < 0 or train.end_rating.max() >= N_STATES
    ):
        raise ValueError(
            f"end_rating must be in 0 to {N_STATES - 1}, got values outside it."
        )
    use = np.ones(len(train), dtype=np.bool_)
    if last_year is not None:
        use = train.end_year <= last_year
    built = train.new_built & use
    rebuilt = train.new_reconstructed & ~train.new_built & use
    end = train.end_rating.astype(np.float64)
    return ActionEffects(
        replace=effect_of(end[built], replace_fallback, min_cases),
        rehab=effect_of(end[rebuilt], rehab_fallback, min_cases),
    )
