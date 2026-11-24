import numpy as np
import pytest

from bridgeplan.markov import (
    EmControl,
    Forecaster,
    allowed_cells,
    count_matrices,
    em_run,
    em_step,
    fit_chain,
    fit_empirical,
    fit_persistence,
    fit_rows,
    objective,
    start_points,
)
from bridgeplan.types import MarkovModel, floor_rows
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
    p, trace, _ = em_run(counts, p0, 0.1, control=EmControl(max_steps=1))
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
    _, trace, converged = em_run(counts, p0, 0.1, control=EmControl(max_steps=2))
    assert not converged
    assert len(trace) == 3


def test_forecaster_protocol_is_satisfied() -> None:
    tr = make_tr([5, 4], [5, 4], [1, 2])
    models: list[Forecaster] = [fit_persistence(tr), fit_empirical(tr), fit_chain(tr)]
    for model in models:
        assert model.predict_proba(tr, tr.gap).shape == (2, 10)


def small_model(p: np.ndarray) -> MarkovModel:
    return MarkovModel(p, 0.0, 0.0, 0, True, 0.0, 0, 0, 0)


def test_model_predict_hand_case() -> None:
    p = np.zeros((10, 10))
    p[0, 0] = 1.0
    for i in range(1, 10):
        p[i, i] = 0.75
        p[i, i - 1] = 0.25
    model = small_model(p)
    tr = make_tr([2, 2, 0], [0, 0, 0], [1, 3, 1])
    out = model.predict_proba(tr, gaps(1, 3, 1))
    one = np.zeros(10)
    one[[1, 2]] = [0.25, 0.75]
    three = np.linalg.matrix_power(p, 3)[2]
    assert three[2] == pytest.approx(0.75**3)
    assert three[1] == pytest.approx(3 * 0.75**2 * 0.25)
    assert np.allclose(out[0], floor_rows(one[None, :])[0])
    assert np.allclose(out[1], floor_rows(three[None, :])[0])
    assert out[2, 0] == pytest.approx(1 - 9e-6, abs=1e-9)


def test_model_clips_gap() -> None:
    p = np.where(allowed_cells(), 1.0, 0.0)
    model = small_model(p / p.sum(axis=1, keepdims=True))
    tr = make_tr([5, 5, 5, 5], [5, 5, 5, 5], [1, 1, 1, 1])
    out = model.predict_proba(tr, gaps(0, 1, 4, 9))
    assert np.allclose(out[0], out[1])
    assert np.allclose(out[2], out[3])
    assert not np.allclose(out[1], out[2])


def test_alpha_must_be_positive() -> None:
    tr = make_tr([5], [5], [1])
    counts = count_matrices(tr, fit_rows(tr))
    p0 = np.where(allowed_cells(), 1.0, 0.0)
    p0 = p0 / p0.sum(axis=1, keepdims=True)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            fit_chain(tr, alpha=bad)
        with pytest.raises(ValueError, match="alpha"):
            fit_empirical(tr, alpha=bad)
        with pytest.raises(ValueError, match="alpha"):
            em_step(counts, p0, bad)
        with pytest.raises(ValueError, match="alpha"):
            em_run(counts, p0, bad)


def test_ratings_must_be_0_to_9() -> None:
    good = make_tr([5], [5], [1])
    for bad in (make_tr([10], [5], [1]), make_tr([5], [-1], [1])):
        with pytest.raises(ValueError, match="ratings"):
            count_matrices(bad, fit_rows(bad))
        with pytest.raises(ValueError, match="ratings"):
            fit_chain(bad)
    wide = make_tr([10], [5], [1])
    models = [fit_persistence(good), fit_empirical(good), fit_chain(good)]
    for model in models:
        with pytest.raises(ValueError, match="ratings"):
            model.predict_proba(wide, wide.gap)
    ignored = make_tr([10], [5], [1], [True])
    assert count_matrices(ignored, fit_rows(ignored)).sum() == 0


def test_left_zero_ignores_work_and_far_gaps() -> None:
    tr = make_tr(
        [0, 0, 0, 5],
        [3, 3, 3, 5],
        [1, 1, 5, 1],
        [False, True, False, False],
    )
    model = fit_chain(tr)
    assert model.n_left_zero == 1
    assert model.n_used == 1


def test_empirical_alpha_argument() -> None:
    tr = make_tr([5, 5], [5, 4], [1, 1])
    probs = fit_empirical(tr, alpha=1.0).predict_proba(make_tr([5], [0], [1]), gaps(1))
    assert probs[0, 5] == pytest.approx(2.0 / 12.0)
    assert probs[0, 0] == pytest.approx(1.0 / 12.0)


def test_persistence_gaps_three_and_four() -> None:
    tr = make_tr(
        [5, 5, 5, 5, 5, 5, 5],
        [5, 4, 5, 6, 5, 5, 4],
        [3, 3, 3, 3, 4, 4, 4],
    )
    model = fit_persistence(tr)
    probs = model.predict_proba(make_tr([5, 5], [0, 0], [3, 4]), gaps(3, 4))
    assert probs[0, 5] == pytest.approx(0.5, abs=1e-5)
    assert probs[0, 4] == pytest.approx(1 / 3, abs=1e-5)
    assert probs[0, 6] == pytest.approx(1 / 6, abs=1e-5)
    assert probs[1, 5] == pytest.approx(2 / 3, abs=1e-5)
    assert probs[1, 4] == pytest.approx(2 / 9, abs=1e-5)


def test_start_points_fallback_and_one_year_rows() -> None:
    tr = make_tr([5, 5, 3], [4, 5, 3], [1, 1, 2])
    counts = count_matrices(tr, fit_rows(tr))
    first, uniform, random = start_points(counts, 0.1, 3)
    assert first[7, 7] == pytest.approx(0.95, abs=1e-5)
    assert first[7, 6] == pytest.approx(0.05, abs=1e-5)
    assert first[7, 8] < 1e-5
    assert first[3, 3] == pytest.approx(0.95, abs=1e-5)
    assert first[0, 0] == 1.0
    assert first[5, 5] == pytest.approx(1.1 / 2.7)
    assert first[5, 4] == pytest.approx(1.1 / 2.7)
    assert uniform[4, 0] == pytest.approx(1 / 6)
    assert uniform[9, 9] == pytest.approx(1 / 10)
    assert uniform[0, 0] == 1.0
    for start in (first, uniform, random):
        assert np.allclose(start.sum(axis=1), 1)
        assert (start[~allowed_cells()] == 0).all()


def test_start_points_seed() -> None:
    counts = np.zeros((4, 10, 10))
    a = start_points(counts, 0.1, 1)[2]
    b = start_points(counts, 0.1, 1)[2]
    c = start_points(counts, 0.1, 2)[2]
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_best_run_is_chosen_with_two_year_data() -> None:
    tr = make_tr([5] * 30 + [4] * 10, [5] * 18 + [4] * 12 + [3] * 5 + [4] * 5, [2] * 40)
    model = fit_chain(tr)
    counts = count_matrices(tr, fit_rows(tr))
    best = max(
        objective(counts, em_run(counts, p0)[0], 0.1)[1]
        for p0 in start_points(counts, 0.1, 0)
    )
    assert model.objective == pytest.approx(best, rel=1e-12)
    runs = [em_run(counts, p0)[0] for p0 in start_points(counts, 0.1, 0)]
    spread = max(float(np.abs(a - b).max()) for a in runs for b in runs)
    assert model.start_diff == pytest.approx(spread)


def test_iterations_match_steps_taken() -> None:
    tr = make_tr([5, 5, 4], [4, 5, 3], [2, 2, 2])
    counts = count_matrices(tr, fit_rows(tr))
    p0 = start_points(counts, 0.1, 0)[0]
    _, trace, converged = em_run(counts, p0, 0.1, control=EmControl(max_steps=3))
    assert not converged
    assert len(trace) == 4
    p, trace, converged = em_run(counts, p0, 0.1)
    assert converged
    again = p0
    for _ in range(len(trace) - 1):
        again = em_step(counts, again, 0.1)
    assert np.array_equal(again, p)
    tr2 = make_tr([5] * 3 + [4] * 2, [5, 4, 5, 3, 4], [2] * 5)
    model = fit_chain(tr2)
    counts2 = count_matrices(tr2, fit_rows(tr2))
    runs = [em_run(counts2, q) for q in start_points(counts2, 0.1, 0)]
    best = max(runs, key=lambda run: run[1][-1])
    assert model.iterations == len(best[1]) - 1
    assert model.iterations > 1


def test_empirical_clips_gaps() -> None:
    tr = make_tr([5, 5, 5, 5], [5, 4, 5, 6], [1, 4, 4, 4])
    model = fit_empirical(tr)
    probs = model.predict_proba(make_tr([5, 5, 5], [0, 0, 0], [4, 9, 0]), gaps(4, 9, 0))
    assert np.allclose(probs[0], probs[1])
    assert not np.allclose(probs[0], probs[2])
    assert probs[0, 4] == pytest.approx(1.1 / 4.0, abs=1e-5)
    assert probs[0, 0] == pytest.approx(0.1 / 4.0, abs=1e-5)
    assert probs[2, 5] == pytest.approx(1.1 / 2.0, abs=1e-5)


def test_stop_rule_is_relative() -> None:
    tr = make_tr([5] * 30 + [4] * 10, [5] * 18 + [4] * 12 + [3] * 5 + [4] * 5, [2] * 40)
    counts = count_matrices(tr, fit_rows(tr)) * 1e6
    p0 = start_points(counts, 0.1, 0)[0]
    _, trace, converged = em_run(counts, p0, 0.1)
    assert converged
    gain = trace[-1] - trace[-2]
    assert gain <= 1e-10 * abs(trace[-1])
    assert gain > 1e-10


def test_floor_rows_hand_row() -> None:
    out = floor_rows(np.array([[1.0, 0.0]]))
    total = 1.0 + 1e-6
    assert out[0, 0] == pytest.approx((1.0) / total, abs=1e-15)
    assert out[0, 1] == pytest.approx(1e-6 / total, abs=1e-15)
    assert abs(out.sum() - 1) < 1e-12


def test_objective_hand_value() -> None:
    counts = np.zeros((4, 10, 10))
    counts[0, 5, 5] = 3
    counts[1, 5, 4] = 2
    p = np.where(allowed_cells(), 1.0, 0.0)
    p = p / p.sum(axis=1, keepdims=True)
    loglik, obj = objective(counts, p, 0.5)
    p2 = p @ p
    want = 3 * np.log(p[5, 5]) + 2 * np.log(p2[5, 4])
    prior = 0.5 * np.log(p[allowed_cells()]).sum()
    assert loglik == pytest.approx(want)
    assert obj == pytest.approx(want + prior)


def test_extra_prior_is_added_to_one_year_counts() -> None:
    tr = make_tr([5, 5, 5], [5, 5, 4], [1, 1, 1])
    counts = count_matrices(tr, fit_rows(tr))
    extra = np.where(allowed_cells(), 2.0, 0.0)
    p0 = np.where(allowed_cells(), 1.0, 0.0)
    p0 = p0 / p0.sum(axis=1, keepdims=True)
    p = em_step(counts, p0, 0.1, extra)
    want = np.where(allowed_cells(), counts[0] + 2.1, 0.0)
    want = want / want.sum(axis=1, keepdims=True)
    assert np.allclose(p, want)


def test_objective_includes_extra_prior() -> None:
    p = np.where(allowed_cells(), 1.0, 0.0)
    p = p / p.sum(axis=1, keepdims=True)
    counts = np.zeros((4, 10, 10))
    extra = np.where(allowed_cells(), 3.0, 0.0)
    _, plain = objective(counts, p, 0.1)
    _, with_extra = objective(counts, p, 0.1, extra)
    assert with_extra < plain


def test_fixed_steps_run_exactly_that_many_steps() -> None:
    tr = make_tr([5] * 40 + [6] * 40, [5] * 38 + [4] * 2 + [6] * 36 + [5] * 4, [1] * 80)
    fixed = EmControl(tol=None, max_steps=7)
    model = fit_chain(tr, control=fixed)
    assert model.iterations == 7
    assert not model.converged


def test_default_control_stops_early() -> None:
    tr = make_tr([5] * 40 + [6] * 40, [5] * 38 + [4] * 2 + [6] * 36 + [5] * 4, [1] * 80)
    model = fit_chain(tr)
    assert model.converged
    assert model.iterations < 5000
