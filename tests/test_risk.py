from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.risk import pof
from bridgeplan.types import (
    BridgeTable,
    CohortModel,
    CohortSpec,
    FloatArray,
    MarkovModel,
)
from markov_helpers import make_cohort_tr


def chain(matrix: FloatArray) -> MarkovModel:
    return MarkovModel(matrix, 0.0, 0.0, 0, True, 0.0, 0, 0, 0)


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


def table(rating: list[int], built: list[int], year: int = 2019) -> BridgeTable:
    m = len(rating)
    return BridgeTable(
        rating=np.array(rating, dtype=np.int64),
        culvert=np.zeros(m, dtype=np.int64),
        material=np.ones(m, dtype=np.int64),
        year_built=np.array(built, dtype=np.int64),
        year=np.full(m, year, dtype=np.int64),
    )


def down_matrix(rate: float) -> FloatArray:
    p = np.eye(10) * (1 - rate)
    p[np.arange(1, 10), np.arange(9)] = rate
    p[0] = 0.0
    p[0, 0] = 1.0
    p[1, 1] = 1 - rate
    return p


def test_pof_shape_and_hand_value() -> None:
    model = chain(down_matrix(0.5))
    out = pof(model, table([5, 9], [2000, 2000]), 3)
    assert out.shape == (2, 3)
    assert out[0, 0] == pytest.approx(0.5)
    assert out[0, 1] == pytest.approx(0.75)
    assert out[1, 0] == 0.0


def test_pof_of_a_poor_bridge_that_cannot_improve_is_one() -> None:
    out = pof(chain(down_matrix(0.3)), table([3], [2000]), 5)
    assert np.allclose(out, 1.0)


def test_pof_years_must_be_positive() -> None:
    with pytest.raises(ValueError, match="years"):
        pof(chain(down_matrix(0.3)), table([3], [2000]), 0)


def test_pof_rejects_bad_ratings() -> None:
    with pytest.raises(ValueError, match="ratings"):
        pof(chain(down_matrix(0.3)), table([10], [2000]), 2)


def test_forecast_moves_into_the_next_age_band() -> None:
    mats = np.stack([np.eye(10)] * 40)
    mats[1] = down_matrix(1.0)
    model = cohort_model(mats)
    out = model.propagate(table([7], [2000]), 3)
    assert out[0, 0, 7] == 1.0
    assert out[0, 1, 6] == 1.0
    assert out[0, 2, 5] == 1.0
    young = model.propagate(table([7], [2015]), 3)
    assert (young[0, :, 7] == 1.0).all()


def test_homogeneous_cohort_model_equals_the_single_chain() -> None:
    p = down_matrix(0.2)
    cohorts = cohort_model(np.stack([p] * 40))
    t = table([9, 7, 5, 3], [1950, 1985, 2005, 2015])
    assert np.allclose(pof(cohorts, t, 12), pof(chain(p), t, 12))


def test_predict_proba_agrees_with_the_chain_when_homogeneous() -> None:
    p = down_matrix(0.2)
    tr = make_cohort_tr([9, 5, 6], [8, 5, 5], [1, 2, 4], [1, 3, 7])
    cohorts = cohort_model(np.stack([p] * 40))
    assert np.allclose(
        cohorts.predict_proba(tr, tr.gap), chain(p).predict_proba(tr, tr.gap)
    )


def test_gap_outside_range_is_clipped() -> None:
    model = cohort_model(np.stack([down_matrix(0.2)] * 40))
    tr = make_cohort_tr([9, 9], [8, 8], [9, 0], [1, 1])
    out = model.predict_proba(tr, tr.gap)
    four = model.predict_proba(tr, np.array([4, 1]))
    assert np.allclose(out, four)
    assert not np.allclose(out[0], out[1])


lower = st.lists(
    st.lists(st.floats(0.01, 1.0), min_size=10, max_size=10), min_size=10, max_size=10
)


def lower_chain(raw: list[list[float]]) -> FloatArray:
    p: FloatArray = np.tril(np.array(raw))
    out: FloatArray = p / p.sum(axis=1, keepdims=True)
    return out


@settings(max_examples=30, deadline=None)
@given(
    lower, st.lists(st.integers(0, 9), min_size=1, max_size=8), st.integers(1900, 2019)
)
def test_pof_never_falls_without_upward_moves(
    raw: list[list[float]], rating: list[int], built: int
) -> None:
    model = chain(lower_chain(raw))
    out = pof(model, table(rating, [built] * len(rating)), 15)
    assert (np.diff(out, axis=1) >= -1e-9).all()


@settings(max_examples=20, deadline=None)
@given(
    st.lists(lower, min_size=2, max_size=2),
    st.lists(st.integers(0, 9), min_size=1, max_size=8),
    st.integers(1900, 2019),
)
def test_cohort_pof_never_falls_without_upward_moves(
    raws: list[list[list[float]]], rating: list[int], built: int
) -> None:
    mats = np.stack([lower_chain(raws[c % 2]) for c in range(40)])
    out = pof(cohort_model(mats), table(rating, [built] * len(rating)), 40)
    assert (np.diff(out, axis=1) >= -1e-9).all()
    assert ((out >= -1e-12) & (out <= 1 + 1e-9)).all()


def test_propagated_rows_sum_to_one() -> None:
    mats = np.stack([down_matrix(0.1 + 0.01 * c) for c in range(40)])
    t = replace(table([9, 5], [1950, 2000]), culvert=np.array([0, 1]))
    steps = cohort_model(mats).propagate(t, 30)
    assert np.allclose(steps.sum(axis=2), 1)


def test_start_year_skips_the_years_before_the_plan() -> None:
    model = chain(down_matrix(0.5))
    t = table([5], [2000], year=2019)
    default = pof(model, t, 5)
    later = pof(model, t, 3, start_year=2022)
    assert np.allclose(later[0], default[0, 2:5])
    same = pof(model, t, 3, start_year=2020)
    assert np.allclose(same, default[:, :3])


def test_start_year_works_per_bridge_for_cohorts() -> None:
    mats = np.stack([down_matrix(0.1 + 0.01 * c) for c in range(40)])
    model = cohort_model(mats)
    t = replace(table([7, 7], [1990, 1990]), year=np.array([2019, 2021]))
    out = pof(model, t, 4, start_year=2023)
    default = pof(model, t, 7)
    assert out.shape == (2, 4)
    assert np.allclose(out[0], default[0, 3:7])
    assert np.allclose(out[1], default[1, 1:5])


def test_start_year_before_an_inspection_is_refused() -> None:
    with pytest.raises(ValueError, match="start_year"):
        pof(chain(down_matrix(0.3)), table([5], [2000], year=2020), 3, 2020)
