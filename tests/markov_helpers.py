from collections.abc import Sequence

import numpy as np

from bridgeplan.types import Counts, Transitions


def make_tr(
    start: Sequence[int],
    end: Sequence[int],
    gap: Sequence[int],
    work: Sequence[bool] | None = None,
) -> Transitions:
    m = len(start)
    zeros = np.zeros(m, dtype=np.int64)
    flags = (
        np.zeros(m, dtype=np.bool_) if work is None else np.array(work, dtype=np.bool_)
    )
    return Transitions(
        rule="test",
        bridge=np.arange(m, dtype=np.int64),
        start_rating=np.array(start, dtype=np.int64),
        end_rating=np.array(end, dtype=np.int64),
        gap=np.array(gap, dtype=np.int64),
        start_year=zeros,
        end_year=zeros,
        culvert=zeros,
        material=zeros,
        year_built=zeros,
        frequency=zeros,
        work=flags,
        counts=Counts({}),
    )
