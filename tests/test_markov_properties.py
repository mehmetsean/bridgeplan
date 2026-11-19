import json
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.markov import (
    EmControl,
    allowed_cells,
    count_matrices,
    em_run,
    fit_chain,
    fit_empirical,
    fit_persistence,
    fit_rows,
    start_points,
)
from bridgeplan.types import FloatArray, Transitions
from markov_helpers import make_tr

row = st.tuples(
    st.integers(0, 9),
    st.integers(0, 9),
    st.integers(1, 4),
)
rows = st.lists(row, min_size=0, max_size=40)


def build(data: list[tuple[int, int, int]]) -> Transitions:
    return make_tr([r[0] for r in data], [r[1] for r in data], [r[2] for r in data])


@settings(max_examples=40, deadline=None)
@given(rows, st.integers(0, 2))
def test_em_objective_never_falls(data: list[tuple[int, int, int]], which: int) -> None:
    tr = build(data)
    keep = fit_rows(tr) & ~tr.leaves_zero
    counts = count_matrices(tr, keep)
    p0 = start_points(counts, 0.1, 1)[which]
    _, trace, _ = em_run(counts, p0, 0.1, control=EmControl(max_steps=60))
    for a, b in zip(trace, trace[1:], strict=False):
        assert b >= a - 1e-12 * abs(a)


@settings(max_examples=40, deadline=None)
@given(rows)
def test_chain_rows_are_valid(data: list[tuple[int, int, int]]) -> None:
    p = fit_chain(build(data)).matrix
    assert (p >= 0).all()
    assert np.allclose(p.sum(axis=1), 1)
    assert (p[~allowed_cells()] == 0).all()
    assert p[0, 0] == 1.0


@settings(max_examples=40, deadline=None)
@given(rows)
def test_forecast_rows_sum_to_one(data: list[tuple[int, int, int]]) -> None:
    tr = build(data)
    for model in (fit_persistence(tr), fit_empirical(tr), fit_chain(tr)):
        out = model.predict_proba(tr, tr.gap)
        assert out.shape == (len(data), 10)
        assert (out > 0).all()
        assert np.allclose(out.sum(axis=1), 1)


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.lists(st.floats(0.01, 1.0), min_size=10, max_size=10),
        min_size=10,
        max_size=10,
    )
)
def test_poor_mass_never_falls_without_upward_moves(raw: list[list[float]]) -> None:
    p: FloatArray = np.tril(np.array(raw))
    p = p / p.sum(axis=1, keepdims=True)
    previous = np.zeros(10)
    for g in range(1, 12):
        poor = np.linalg.matrix_power(p, g)[:, :5].sum(axis=1)
        assert (poor >= previous - 1e-9).all()
        previous = poor


def simulate(
    p: FloatArray, n: int, seed: int
) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    weights = np.array([100, 300, 600, 3000, 8000, 20000, 25000, 35000, 45000, 63000])
    start = rng.choice(10, size=n, p=weights / weights.sum())
    gap = rng.choice([1, 2, 4], size=n, p=[0.3, 0.6, 0.1])
    end = np.zeros(n, dtype=np.int64)
    for g in (1, 2, 4):
        power = np.linalg.matrix_power(p, g)
        for i in range(10):
            idx = np.where((gap == g) & (start == i))[0]
            end[idx] = rng.choice(10, size=len(idx), p=power[i])
    return start.tolist(), end.tolist(), gap.tolist()


def test_recovers_true_matrix() -> None:
    path = Path(__file__).parent / "fixtures" / "p_true.json"
    p_true = np.array(json.loads(path.read_text())["p"])
    start, end, gap = simulate(p_true, 200_000, seed=7)
    model = fit_chain(make_tr(start, end, gap))
    draws = np.bincount(start, minlength=10)
    for i in range(10):
        limit = 0.01 if draws[i] >= 1000 else 0.05
        assert np.abs(model.matrix[i] - p_true[i]).max() <= limit
    assert model.converged
    assert model.n_zero_prob == 0
    assert model.start_diff < 1e-3


@settings(max_examples=30, deadline=None)
@given(rows, st.integers(0, 2), st.floats(0.0, 50.0))
def test_em_objective_never_falls_with_prior(
    data: list[tuple[int, int, int]], which: int, kappa: float
) -> None:
    tr = build(data)
    keep = fit_rows(tr) & ~tr.leaves_zero
    counts = count_matrices(tr, keep)
    extra = kappa * fit_chain(tr).matrix
    p0 = start_points(counts, 0.1, 1)[which]
    _, trace, _ = em_run(counts, p0, 0.1, control=EmControl(max_steps=60), extra=extra)
    for a, b in zip(trace, trace[1:], strict=False):
        assert b >= a - 1e-12 * abs(a)
