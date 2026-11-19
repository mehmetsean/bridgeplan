from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from bridgeplan.types import STATE_TYPE, Counts, Transitions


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
        new_built=zeros.astype(np.bool_),
        new_reconstructed=zeros.astype(np.bool_),
        deck_area=np.zeros(m),
        nhs=zeros,
        state=np.full(m, b"011", dtype=STATE_TYPE),
        counts=Counts({}),
    )


def make_cohort_tr(
    start: Sequence[int],
    end: Sequence[int],
    gap: Sequence[int],
    material: Sequence[int],
    culvert: Sequence[int] | None = None,
    built: Sequence[int] | None = None,
    year: int = 2010,
) -> Transitions:
    base = make_tr(start, end, gap)
    m = len(start)
    return replace(
        base,
        material=np.array(material, dtype=np.int64),
        culvert=np.zeros(m, dtype=np.int64)
        if culvert is None
        else np.array(culvert, dtype=np.int64),
        year_built=np.full(m, 2000, dtype=np.int64)
        if built is None
        else np.array(built, dtype=np.int64),
        start_year=np.full(m, year, dtype=np.int64),
    )
