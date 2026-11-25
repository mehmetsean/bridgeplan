import re

import numpy as np
import pytest

from bridgeplan.options import Plan, make_plan
from bridgeplan.plan_intervals import bridge_benefits, plan_intervals
from solve_helpers import options_of

ROWS = [
    (0, 0, 1, 4.0, 10.0),
    (1, 0, 1, 4.0, 10.0),
    (2, 0, 1, 4.0, 10.0),
    (3, 0, 1, 4.0, 10.0),
    (3, 1, 2, 9.0, 3.0),
]


def test_per_bridge_sums_hand_values() -> None:
    options = options_of(ROWS)
    got = bridge_benefits(options, make_plan(options, [0, 2, 4]), 5)
    assert got.tolist() == [10.0, 0.0, 10.0, 3.0, 0.0]


def test_equal_benefits_give_a_point_interval() -> None:
    options = options_of(ROWS)
    got = plan_intervals(options, make_plan(options, [0, 1, 2, 3]), 4, draws=200)
    assert (got.avoided.estimate, got.avoided.lower, got.avoided.upper) == (
        40.0,
        40.0,
        40.0,
    )
    assert (got.per_dollar.estimate, got.per_dollar.lower) == (2.5, 2.5)
    assert got.per_dollar.upper == 2.5


def test_one_treated_bridge_of_two_hand_interval() -> None:
    options = options_of([(1, 0, 1, 5.0, 12.0)])
    got = plan_intervals(options, make_plan(options, [0]), 2)
    assert (got.avoided.estimate, got.avoided.lower, got.avoided.upper) == (
        12.0,
        0.0,
        24.0,
    )
    assert got.per_dollar.estimate == pytest.approx(2.4)
    assert got.per_dollar.lower == 0.0
    assert got.per_dollar.upper == pytest.approx(4.8)


def test_same_seed_same_interval_and_other_seed_differs() -> None:
    rng = np.random.default_rng(5)
    n = 60
    benefit = rng.uniform(1, 20, n)
    options = options_of([(i, 0, 1, 2.0, float(benefit[i])) for i in range(n)])
    plan = make_plan(options, list(range(n)))
    one = plan_intervals(options, plan, n, seed=7)
    two = plan_intervals(options, plan, n, seed=7)
    other = plan_intervals(options, plan, n, seed=8)
    assert one == two
    assert one.avoided != other.avoided


def test_interval_brackets_the_estimate_and_is_not_a_point() -> None:
    rng = np.random.default_rng(6)
    n = 80
    benefit = rng.uniform(1, 20, n)
    options = options_of([(i, 0, 1, 2.0, float(benefit[i])) for i in range(n)])
    got = plan_intervals(options, make_plan(options, list(range(n))), n)
    assert got.avoided.estimate == pytest.approx(float(benefit.sum()))
    assert got.avoided.lower < got.avoided.estimate < got.avoided.upper
    assert got.per_dollar.lower < got.per_dollar.estimate < got.per_dollar.upper
    assert got.per_dollar.estimate == pytest.approx(got.avoided.estimate / (2.0 * n))


def test_one_bridge_gives_a_point_interval() -> None:
    options = options_of([(0, 0, 1, 2.0, 7.0)])
    got = plan_intervals(options, make_plan(options, [0]), 1)
    assert (got.avoided.estimate, got.avoided.lower, got.avoided.upper) == (
        7.0,
        7.0,
        7.0,
    )
    assert got.per_dollar.estimate == 3.5


def test_empty_plan_is_all_zero() -> None:
    options = options_of(ROWS)
    empty = Plan(np.zeros(0, dtype=np.int64), 0.0)
    got = plan_intervals(options, empty, 6)
    assert (got.avoided.estimate, got.avoided.lower, got.avoided.upper) == (0, 0, 0)
    assert (got.per_dollar.estimate, got.per_dollar.upper) == (0, 0)


def test_free_plan_has_zero_per_dollar() -> None:
    options = options_of([(0, 0, 1, 0.0, 5.0), (1, 0, 1, 0.0, 5.0)])
    got = plan_intervals(options, make_plan(options, [0, 1]), 2)
    assert got.avoided.estimate == 10.0
    assert (got.per_dollar.estimate, got.per_dollar.lower) == (0.0, 0.0)


def test_no_bridges_is_refused() -> None:
    options = options_of([])
    empty = Plan(np.zeros(0, dtype=np.int64), 0.0)
    with pytest.raises(ValueError, match=re.escape("no rows to bootstrap")):
        plan_intervals(options, empty, 0)


def test_a_bridge_beyond_n_bridges_is_refused() -> None:
    options = options_of([(3, 0, 1, 1.0, 1.0)])
    with pytest.raises(
        ValueError, match=re.escape("a chosen option names a bridge beyond n_bridges")
    ):
        plan_intervals(options, make_plan(options, [0]), 3)
