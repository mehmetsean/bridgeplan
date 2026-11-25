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


def test_one_treated_bridge_of_two_hand_interval_default_seed() -> None:
    """Needs the draws of seed 2026: each end holds about 27 percent of them."""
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


def test_more_bridges_give_a_narrower_interval() -> None:
    pattern = [float(v) for v in range(1, 21)]

    def width(copies: int) -> float:
        n = len(pattern) * copies
        rows = [(i, 0, 1, 1.0, pattern[i % 20]) for i in range(n)]
        options = options_of(rows)
        got = plan_intervals(options, make_plan(options, list(range(n))), n).avoided
        return (got.upper - got.lower) / got.estimate

    assert width(1) > 0.1
    assert width(16) < width(1) / 2


def test_defaults_are_the_documented_ones() -> None:
    names = plan_intervals.__defaults__
    assert names == (1000, 2026, 0.95)


def test_negative_n_bridges_is_refused() -> None:
    options = options_of([])
    empty = Plan(np.zeros(0, dtype=np.int64), 0.0)
    with pytest.raises(ValueError, match=re.escape("n_bridges must be 0 or more")):
        plan_intervals(options, empty, -1)


BAD_ROWS = [
    ((-1, 0, 1, 1.0, 1.0), "bridge numbers must be 0 or more"),
    ((0, 0, 0, 1.0, 1.0), "option years must be from 1 to 10"),
    ((0, 0, 11, 1.0, 1.0), "option years must be from 1 to 10"),
    ((0, 2, 1, 1.0, 1.0), "actions must be 0 or 1"),
    ((0, -1, 1, 1.0, 1.0), "actions must be 0 or 1"),
    ((0, 0, 1, -1.0, 1.0), "costs must be 0 or more"),
    ((0, 0, 1, float("nan"), 1.0), "costs and benefits must be finite"),
    ((0, 0, 1, float("inf"), 1.0), "costs and benefits must be finite"),
    ((0, 0, 1, 1.0, float("nan")), "costs and benefits must be finite"),
]


@pytest.mark.parametrize(("row", "message"), BAD_ROWS)
def test_bad_option_rows_are_refused(
    row: tuple[int, int, int, float, float], message: str
) -> None:
    options = options_of([row])
    with pytest.raises(ValueError, match=re.escape(message)):
        plan_intervals(options, make_plan(options, [0]), 3)


def test_a_wrong_objective_is_refused() -> None:
    options = options_of([(0, 0, 1, 1.0, 5.0)])
    with pytest.raises(
        ValueError, match=re.escape("plan objective does not match its option rows")
    ):
        plan_intervals(options, Plan(np.array([0]), 4.0), 3)


@pytest.mark.parametrize("chosen", [np.array([0.0]), np.array([[0]]), np.array([True])])
def test_a_bad_chosen_array_is_refused(chosen: np.ndarray) -> None:
    options = options_of([(0, 0, 1, 1.0, 5.0)])
    with pytest.raises(
        ValueError,
        match=re.escape("chosen must be a 1-D array of whole numbers"),
    ):
        plan_intervals(options, Plan(chosen, 5.0), 3)


def test_a_row_outside_the_options_is_refused() -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0)])
    for rows in ([1], [-1]):
        with pytest.raises(
            ValueError, match=re.escape("chosen rows must be within the options")
        ):
            plan_intervals(options, Plan(np.array(rows), 0.0), 3)


def test_two_rows_for_one_bridge_are_refused() -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0), (0, 1, 2, 1.0, 1.0)])
    with pytest.raises(
        ValueError, match=re.escape("a plan holds two options for one bridge")
    ):
        plan_intervals(options, make_plan(options, [0, 1]), 3)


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
