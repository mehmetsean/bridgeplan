import numpy as np
import pytest

from bridgeplan.markov import (
    Forecaster,
    allowed_cells,
    count_matrices,
    em_run,
    fit_chain,
    fit_empirical,
    fit_persistence,
    fit_rows,
)
from bridgeplan.types import floor_rows
from markov_helpers import make_tr


def gaps(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def test_floor_rows_floors_then_sums_to_one() -> None:
    out = floor_rows(np.array([[1.0, 0.0], [0.5, 0.5]]))
    assert np.allclose(out.sum(axis=1), 1)
    assert out[0, 1] > 0


def test_fit_rows_drops_work_and_far_gaps() -> None:
    tr = make_tr(
        [5, 5, 5, 5, 5],
        [5, 5, 5, 5, 5],
        [1, 4, 5, 0, 2],
        [False, False, False, False, True],
    )
    assert fit_rows(tr).tolist() == [True, True, False, False, False]


def test_persistence_hand_case() -> None:
    tr = make_tr(
        [5, 5, 5, 5, 5, 5, 5, 5],
        [5, 4, 6, 4, 5, 5, 5, 5],
        [1, 1, 1, 1, 2, 2, 2, 2],
    )
    model = fit_persistence(tr)
    e = {1: 3 / 4, 2: 0.0}
    probs = model.predict_proba(
        make_tr([5, 5, 0, 9], [0, 0, 0, 0], [1, 2, 1, 1]), gaps(1, 2, 1, 1)
    )
    down = 2 / 3
    assert probs[0, 5] == pytest.approx(1 - e[1], abs=1e-5)
    assert probs[0, 4] == pytest.approx(e[1] * down, abs=1e-5)
    assert probs[0, 6] == pytest.approx(e[1] * (1 - down), abs=1e-5)
    assert probs[1, 5] == pytest.approx(1.0, abs=1e-5)
    assert probs[2, 1] == pytest.approx(0.75, abs=1e-5)
    assert probs[3, 8] == pytest.approx(0.75, abs=1e-5)


def test_persistence_with_no_data() -> None:
    model = fit_persistence(make_tr([], [], []))
    probs = model.predict_proba(make_tr([3], [3], [1]), gaps(1))
    assert probs[0, 3] == pytest.approx(1.0, abs=1e-5)


def test_persistence_missing_gap_uses_overall_share() -> None:
    tr = make_tr([5, 5], [5, 4], [1, 1])
    model = fit_persistence(tr)
    probs = model.predict_proba(make_tr([5], [5], [3]), gaps(3))
    assert probs[0, 5] == pytest.approx(0.5, abs=1e-5)


def test_empirical_hand_case() -> None:
    tr = make_tr([5, 5, 5, 3], [5, 4, 5, 3], [1, 1, 1, 2])
    model = fit_empirical(tr, alpha=0.1)
    probs = model.predict_proba(make_tr([5, 3, 7], [0, 0, 0], [1, 2, 4]), gaps(1, 2, 4))
    assert probs[0, 5] == pytest.approx(2.1 / (3 + 1.0))
    assert probs[0, 4] == pytest.approx(1.1 / 4.0)
    assert probs[0, 0] == pytest.approx(0.1 / 4.0)
    assert probs[1, 3] == pytest.approx(1.1 / 2.0)
    assert probs[2, 0] == pytest.approx(0.1)


def test_empirical_ignores_work_rows() -> None:
    tr = make_tr([5, 5], [5, 9], [1, 1], [False, True])
    probs = fit_empirical(tr).predict_proba(make_tr([5], [0], [1]), gaps(1))
    assert probs[0, 9] == pytest.approx(0.1 / 2.0)


def test_one_year_gaps_give_smoothed_counts_in_one_step() -> None:
    tr = make_tr([5, 5, 5, 3, 3], [5, 5, 4, 3, 2], [1, 1, 1, 1, 1])
    counts = count_matrices(tr, fit_rows(tr))
    start = np.full((10, 10), 0.1)
    p0 = np.where(allowed_cells(), start, 0.0)
    p0 = p0 / p0.sum(axis=1, keepdims=True)
    p, trace, _ = em_run(counts, p0, 0.1, max_steps=1)
    assert len(trace) == 2
    n = counts[0] + 0.1
    want = np.where(allowed_cells(), n, 0.0)
    want = want / want.sum(axis=1, keepdims=True)
    assert np.allclose(p, want)
    assert p[0, 0] == 1.0


def test_chain_counts_dropped_and_zero_prob() -> None:
    tr = make_tr(
        [0, 0, 5, 5, 5, 6],
        [0, 3, 5, 8, 4, 6],
        [1, 1, 1, 1, 2, 1],
        [False, False, False, False, False, True],
    )
    model = fit_chain(tr)
    assert model.n_left_zero == 1
    assert model.n_zero_prob == 1
    assert model.n_used == 4
    assert model.matrix[0, 0] == 1.0
    assert model.converged
    assert model.iterations > 0
    assert model.start_diff >= 0
    assert model.objective <= model.loglik


def test_chain_without_data_is_uniform_on_allowed() -> None:
    model = fit_chain(make_tr([], [], []))
    assert model.matrix[3, 4] == pytest.approx(1 / 5)
    assert model.matrix[3, 5] == 0.0


def test_chain_reports_no_convergence_when_capped() -> None:
    tr = make_tr([5, 5, 4], [4, 5, 3], [2, 2, 2])
    counts = count_matrices(tr, fit_rows(tr))
    p0 = np.where(allowed_cells(), 1.0, 0.0)
    p0 = p0 / p0.sum(axis=1, keepdims=True)
    _, trace, converged = em_run(counts, p0, 0.1, max_steps=2)
    assert not converged
    assert len(trace) == 3


def test_forecaster_protocol_is_satisfied() -> None:
    tr = make_tr([5, 4], [5, 4], [1, 2])
    models: list[Forecaster] = [fit_persistence(tr), fit_empirical(tr), fit_chain(tr)]
    for model in models:
        assert model.predict_proba(tr, tr.gap).shape == (2, 10)
