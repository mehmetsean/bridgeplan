import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import ladder
from bridgeplan.baselines import greedy_ratio
from bridgeplan.options import Options, check_plan, pick, plan_feasible
from bridgeplan.plan import LpBound, SolveSettings, solve_lp, solve_milp
from solve_helpers import brute_force, options_of, random_options

EXACT = SolveSettings(30.0, 0.0, 0)
YEARS = 2

row_strategy = st.tuples(
    st.integers(0, 3),
    st.integers(0, 1),
    st.integers(1, YEARS),
    st.integers(0, 12).map(lambda v: v / 2),
    st.integers(-2, 20).map(lambda v: v / 2),
)
menus = st.lists(row_strategy, min_size=1, max_size=9)
money = st.lists(
    st.integers(0, 30).map(lambda v: v / 2), min_size=YEARS, max_size=YEARS
)


def hard_instance() -> tuple[Options, list[float]]:
    options = random_options(1500, 10, 1)
    return options, [float(np.sort(options.cost)[:1500].sum() * 0.06)] * 10


@given(menus, money)
@settings(max_examples=80, deadline=None)
def test_ladder_matches_brute_force_and_the_reference_milp(
    rows: list[tuple[int, int, int, float, float]], budget: list[float]
) -> None:
    options = options_of(rows)
    found = ladder.solve_ladder(options, budget, EXACT)
    best = brute_force(options, budget)
    assert found.status == "optimal"
    assert found.step == "milp_optimal"
    assert not found.heuristic
    assert found.objective == pytest.approx(best, abs=1e-6)
    assert found.objective == pytest.approx(
        solve_milp(options, budget, EXACT).objective, abs=1e-6
    )
    assert found.dual_bound >= best - 1e-6
    assert found.dual_bound >= found.objective
    assert found.gap == pytest.approx(0.0, abs=1e-6)


@given(menus, money)
@settings(max_examples=80, deadline=None)
def test_ladder_plan_is_feasible_and_never_below_greedy(
    rows: list[tuple[int, int, int, float, float]], budget: list[float]
) -> None:
    options = options_of(rows)
    found = ladder.solve_ladder(options, budget, EXACT)
    check_plan(options, found.plan, 4, YEARS)
    assert plan_feasible(options, found.plan, budget)
    assert found.objective >= greedy_ratio(options, budget).objective - 1e-9
    assert found.options_after_prune == len(options)
    assert found.options_after_fixing <= len(options)


@given(menus, money)
@settings(max_examples=80, deadline=None)
def test_fixing_never_removes_the_optimum(
    rows: list[tuple[int, int, int, float, float]], budget: list[float]
) -> None:
    options = options_of(rows)
    greedy = greedy_ratio(options, budget)
    lp = solve_lp(options, budget)
    keep = ladder.fixing_keep(options, lp, greedy.objective)
    keep[greedy.chosen] = True
    assert brute_force(pick(options, keep), budget) == pytest.approx(
        brute_force(options, budget), abs=1e-9
    )


@given(menus, money)
@settings(max_examples=80, deadline=None)
def test_fix_and_solve_is_feasible_and_not_above_the_optimum(
    rows: list[tuple[int, int, int, float, float]], budget: list[float]
) -> None:
    options = options_of(rows)
    greedy = greedy_ratio(options, budget)
    lp = solve_lp(options, budget)
    plan, _ = ladder.fix_and_solve(options, np.array(budget), lp, greedy, EXACT, 10.0)
    assert plan_feasible(options, plan, budget)
    assert plan.objective <= brute_force(options, budget) + 1e-6
    assert plan.objective <= lp.bound + 1e-6


def test_fixing_removes_rows_on_a_hand_built_instance() -> None:
    rows = [
        (0, 0, 1, 10.0, 100.0),
        (0, 1, 2, 10.0, 5.0),
        (1, 0, 1, 10.0, 90.0),
        (1, 1, 2, 10.0, 80.0),
        (2, 0, 1, 10.0, 1.0),
        (2, 1, 2, 10.0, 1.0),
    ]
    options = options_of(rows)
    found = ladder.solve_ladder(options, [10.0, 10.0], EXACT, options_before=9)
    assert found.options_before == 9
    assert found.options_after_prune == 6
    assert found.options_after_fixing == 4
    assert found.lp_bound == pytest.approx(180.0)
    assert found.objective == pytest.approx(180.0)
    assert found.plan.chosen.tolist() == [0, 3]
    lp = solve_lp(options, [10.0, 10.0])
    keep = ladder.fixing_keep(options, lp, 180.0)
    assert np.flatnonzero(~keep).tolist() == [1, 4]


def test_a_menu_with_no_gain_gives_an_empty_optimal_plan() -> None:
    options = options_of([(0, 0, 1, 1.0, -1.0), (1, 1, 2, 2.0, -3.0)])
    found = ladder.solve_ladder(options, [5.0, 5.0], EXACT)
    assert found.status == "optimal"
    assert len(found.plan.chosen) == 0
    assert found.options_after_fixing == 0
    assert found.dual_bound == 0.0


def test_an_empty_menu() -> None:
    found = ladder.solve_ladder(options_of([]), [1.0], EXACT, options_before=5)
    assert (found.status, found.step, found.found) == ("optimal", "empty", True)
    assert found.options_before == 5
    assert found.options_after_prune == 0
    assert found.objective == 0.0


def test_the_time_limit_path_is_a_heuristic_with_a_valid_bound() -> None:
    options, budget = hard_instance()
    limit = 1.0
    found = ladder.solve_ladder(options, budget, SolveSettings(limit, 0.0, 0))
    greedy = greedy_ratio(options, budget)
    assert found.step == "fix_and_solve"
    assert found.heuristic
    assert found.status != "optimal"
    assert found.dual_bound >= found.objective >= greedy.objective
    assert found.dual_bound <= found.lp_bound + 1e-6
    assert found.gap >= 0
    assert plan_feasible(options, found.plan, budget)
    assert found.options_after_fixing < found.options_after_prune
    assert found.fractional > 0
    assert found.lp_seconds <= found.seconds <= limit * 1.05


def test_the_ladder_is_repeatable() -> None:
    options = random_options(12, 3, 3)
    budget = [float(options.cost.sum() * 0.04)] * 3
    one = ladder.solve_ladder(options, budget, EXACT)
    two = ladder.solve_ladder(options, budget, EXACT)
    assert one.plan.chosen.tolist() == two.plan.chosen.tolist()
    assert one.objective == two.objective


def test_a_tiny_limit_returns_the_greedy_plan_and_an_open_bound() -> None:
    options, budget = hard_instance()
    found = ladder.solve_ladder(options, budget, SolveSettings(1e-9, 0.0, 0))
    greedy = greedy_ratio(options, budget)
    assert found.status == "time_limit"
    assert found.step == "incumbent"
    assert found.heuristic
    assert found.objective == greedy.objective
    assert math.isinf(found.dual_bound)
    assert math.isinf(found.gap)


def test_a_failed_lp_leaves_every_row_in_and_keeps_the_greedy_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = random_options(12, 3, 2)
    budget = [float(options.cost.sum() * 0.04)] * 3
    real = solve_lp(options, budget)
    broken = LpBound(real.bound, real.fractional, False, real.x, real.dual, False)
    monkeypatch.setattr(ladder, "solve_lp", lambda *args: broken)
    found = ladder.solve_ladder(options, budget, EXACT)
    assert found.status == "optimal"
    assert found.options_after_fixing == len(options)
    assert found.objective == pytest.approx(
        solve_milp(options, budget, EXACT).objective
    )
    assert found.dual_bound >= found.objective


def test_step_four_keeps_the_lp_choice_when_the_lp_is_whole() -> None:
    options = options_of([(0, 0, 1, 4.0, 9.0), (1, 0, 1, 5.0, 8.0)])
    lp = solve_lp(options, [10.0])
    plan, nodes = ladder.fix_and_solve(
        options, np.array([10.0]), lp, greedy_ratio(options, [10.0]), EXACT, 5.0
    )
    assert plan.chosen.tolist() == [0, 1]
    assert nodes == 0


def test_near_ties_stay_free_in_step_four() -> None:
    options = options_of([(0, 0, 1, 5.0, 10.0), (0, 1, 1, 5.0, 10.0)])
    lp = solve_lp(options, [5.0])
    fixed, picked = ladder.split_bridges(options, lp, 1.0)
    assert not fixed.any()
    assert picked.sum() == 1


@pytest.mark.parametrize(
    ("budget", "before", "message"),
    [
        ([-1.0], None, "budgets must be 0 or more"),
        ([], None, "non-empty"),
        ([float("nan")], None, "finite"),
        ([5.0], 1, "options_before"),
    ],
)
def test_validation_errors(
    budget: list[float], before: int | None, message: str
) -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0), (1, 0, 1, 1.0, 1.0)])
    with pytest.raises(ValueError, match=message):
        ladder.solve_ladder(options, budget, EXACT, before)


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="time_limit"):
        SolveSettings(0.0, 0.0, 0)
