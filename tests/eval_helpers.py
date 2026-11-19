from dataclasses import replace

import numpy as np

from bridgeplan.types import Transitions
from markov_helpers import make_tr


def make_years(
    m: int = 3000,
    seed: int = 0,
    first: int = 2008,
    last: int = 2025,
) -> Transitions:
    rng = np.random.default_rng(seed)
    start = rng.integers(3, 9, m)
    gap = rng.choice([1, 2, 4], m, p=[0.3, 0.6, 0.1])
    drop = rng.random(m) < 0.1 * gap
    end = np.where(drop, np.maximum(start - 1, 0), start)
    end_year = rng.integers(first, last + 1, m)
    freq = gap * 12
    freq[rng.random(m) < 0.1] = 0
    base = make_tr(start.tolist(), end.tolist(), gap.tolist())
    return replace(
        base,
        start_year=end_year - gap,
        end_year=end_year,
        frequency=freq.astype(np.int64),
        work=rng.random(m) < 0.05,
        material=rng.integers(0, 10, m),
        year_built=np.full(m, 1980, dtype=np.int64),
    )
