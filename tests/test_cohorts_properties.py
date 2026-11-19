import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.cohorts import fit_cohorts
from bridgeplan.markov import allowed_cells, fit_chain
from bridgeplan.types import CohortSpec, Transitions, table_of
from markov_helpers import make_cohort_tr

row = st.tuples(
    st.integers(0, 9),
    st.integers(0, 9),
    st.integers(1, 4),
    st.integers(0, 9),
    st.integers(0, 1),
    st.integers(1900, 2010),
)
rows = st.lists(row, min_size=1, max_size=40)


def build(data: list[tuple[int, int, int, int, int, int]]) -> Transitions:
    return make_cohort_tr(
        [r[0] for r in data],
        [r[1] for r in data],
        [r[2] for r in data],
        [r[3] for r in data],
        [r[4] for r in data],
        [r[5] for r in data],
    )


@settings(max_examples=25, deadline=None)
@given(rows, st.floats(0.0, 500.0))
def test_every_cohort_row_is_valid(
    data: list[tuple[int, int, int, int, int, int]], kappa: float
) -> None:
    model = fit_cohorts(build(data), kappa=kappa)
    assert (model.matrices >= 0).all()
    assert np.allclose(model.matrices.sum(axis=2), 1)
    assert (model.matrices[:, ~allowed_cells()] == 0).all()
    assert (model.matrices[:, 0, 0] == 1).all()


@settings(max_examples=25, deadline=None)
@given(rows)
def test_kappa_zero_equals_the_cohort_estimate(
    data: list[tuple[int, int, int, int, int, int]],
) -> None:
    tr = build(data)
    spec = CohortSpec()
    model = fit_cohorts(tr, spec, kappa=0.0)
    cohort = spec.cohort_of(table_of(tr))
    for c in np.unique(cohort):
        mine = cohort == c
        sub = build([d for d, keep in zip(data, mine, strict=True) if keep])
        used = model.models[int(c)].n_used
        if used:
            assert np.allclose(model.matrices[c], fit_chain(sub).matrix, atol=1e-9)


@settings(max_examples=25, deadline=None)
@given(rows)
def test_very_large_kappa_equals_the_pooled_matrix(
    data: list[tuple[int, int, int, int, int, int]],
) -> None:
    model = fit_cohorts(build(data), kappa=1e9)
    for c in range(40):
        assert np.allclose(model.matrices[c], model.pooled.matrix, atol=1e-4)


@settings(max_examples=25, deadline=None)
@given(rows)
def test_forecast_rows_sum_to_one(
    data: list[tuple[int, int, int, int, int, int]],
) -> None:
    tr = build(data)
    out = fit_cohorts(tr, kappa=5.0).predict_proba(tr, tr.gap)
    assert out.shape == (len(data), 10)
    assert (out > 0).all()
    assert np.allclose(out.sum(axis=1), 1)
