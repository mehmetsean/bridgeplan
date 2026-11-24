import numpy as np

from bridgeplan.risk import ActionEffect, ActionEffects
from bridgeplan.types import (
    N_STATES,
    STATE_TYPE,
    BridgeTable,
    CohortModel,
    CohortSpec,
    FloatArray,
    MarkovModel,
)


def chain(matrix: FloatArray) -> MarkovModel:
    return MarkovModel(matrix, 0.0, 0.0, 0, True, 0.0, 0, 0, 0)


def down_matrix(rate: float) -> FloatArray:
    p = np.eye(N_STATES) * (1 - rate)
    p[np.arange(1, N_STATES), np.arange(N_STATES - 1)] = rate
    p[0] = 0.0
    p[0, 0] = 1.0
    return p


def cohort_model(matrices: FloatArray) -> CohortModel:
    pooled = chain(matrices[0])
    return CohortModel(
        spec=CohortSpec(),
        pooled=pooled,
        matrices=matrices,
        models=tuple(chain(m) for m in matrices),
        kappa=0.0,
        small=(),
    )


def plan_table(
    rating: list[int],
    area: list[float],
    nhs: list[int] | None = None,
    built: list[int] | None = None,
    year: int = 2025,
) -> BridgeTable:
    m = len(rating)
    return BridgeTable(
        rating=np.array(rating, dtype=np.int64),
        culvert=np.zeros(m, dtype=np.int64),
        material=np.ones(m, dtype=np.int64),
        year_built=np.array(built or [2000] * m, dtype=np.int64),
        year=np.full(m, year, dtype=np.int64),
        deck_area=np.array(area),
        nhs=np.array(nhs or [1] * m, dtype=np.int64),
        state=np.full(m, b"010", dtype=STATE_TYPE),
    )


def point(rating: int, n_cases: int = 1000) -> ActionEffect:
    probs = np.zeros(N_STATES)
    probs[rating] = 1.0
    return ActionEffect(probs, n_cases, False)


def effects(replace: ActionEffect, rehab: ActionEffect) -> ActionEffects:
    return ActionEffects(replace=replace, rehab=rehab)
