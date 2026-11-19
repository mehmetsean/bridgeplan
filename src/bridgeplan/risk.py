import numpy as np

from bridgeplan.types import (
    POOR_STATES,
    BridgeTable,
    CohortModel,
    FloatArray,
    MarkovModel,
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
