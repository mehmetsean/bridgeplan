import re
from typing import Any

import numpy as np
import pytest

from bridgeplan import plan as plan_module
from bridgeplan.assumptions import Assumptions
from bridgeplan.options import plan_spend
from bridgeplan.plan import SolveSettings, solve_lp, solve_milp
from solve_helpers import Row, brute_force, options_of, random_options

EXACT = SolveSettings(time_limit=60.0, gap=0.0, seed=1)

TWO_YEARS: list[Row] = [
    (0, 0, 1, 8.0, 10.0),
    (0, 1, 1, 4.0, 6.0),
    (0, 0, 2, 8.0, 9.0),
    (1, 0, 1, 6.0, 7.0),
    (1, 1, 2, 5.0, 5.0),
    (2, 1, 1, 5.0, 4.0),
    (2, 0, 2, 7.0, 8.0),
]
KNAPSACK: list[Row] = [
    (0, 0, 1, 6.0, 7.5),
    (1, 0, 1, 5.0, 5.5),
    (2, 0, 1, 5.0, 5.5),
]


def test_two_year_instance_has_the_hand_value() -> None:
    options = options_of(TWO_YEARS)
    got = solve_milp(options, [10.0, 10.0], EXACT)
    assert got.status == "optimal"
    assert got.found
    assert got.plan.chosen.tolist() == [1, 3, 6]
    assert got.objective == 6.0 + 7.0 + 8.0
    assert brute_force(options, [10.0, 10.0]) == 21.0
    assert got.dual_bound == pytest.approx(21.0)
    assert got.gap == 0.0
    assert got.nodes >= 0
    assert got.seconds >= 0.0


def test_knapsack_instance_has_the_hand_value() -> None:
    options = options_of(KNAPSACK)
    got = solve_milp(options, [10.0], EXACT)
    assert got.plan.chosen.tolist() == [1, 2]
    assert got.objective == 5.5 + 5.5
    assert brute_force(options, [10.0]) == 11.0


def test_budget_binds_in_every_year() -> None:
    options = options_of(TWO_YEARS)
    got = solve_milp(options, [10.0, 10.0], EXACT)
    assert plan_spend(options, got.plan, 2).tolist() == [10.0, 7.0]
    tight = solve_milp(options, [10.0, 6.0], EXACT)
    assert tight.objective == brute_force(options, [10.0, 6.0]) == 15.0


def test_zero_budget_buys_nothing() -> None:
    got = solve_milp(options_of(TWO_YEARS), [0.0, 0.0], EXACT)
    assert got.status == "optimal"
    assert got.plan.chosen.tolist() == []
    assert got.objective == 0.0


def test_no_options_is_an_optimal_empty_plan() -> None:
    got = solve_milp(options_of([]), [5.0], EXACT)
    assert (got.status, got.found, got.objective, got.dual_bound) == (
        "optimal",
        True,
        0.0,
        0.0,
    )
    lp = solve_lp(options_of([]), [5.0])
    assert (lp.bound, lp.fractional, lp.basic, len(lp.x)) == (0.0, 0, True, 0)


def test_lp_bound_and_fractional_count_have_the_hand_value() -> None:
    lp = solve_lp(options_of(KNAPSACK), [10.0])
    assert lp.bound == pytest.approx(7.5 + 0.8 * 5.5)
    assert lp.fractional == 1
    assert lp.basic
    assert np.sort(lp.x).tolist() == pytest.approx([0.0, 0.8, 1.0])


def test_lp_of_the_two_year_instance_is_above_the_milp() -> None:
    lp = solve_lp(options_of(TWO_YEARS), [10.0, 10.0])
    assert lp.bound >= 21.0 - 1e-9
    assert lp.fractional <= 2


def test_lp_with_a_whole_solution_has_no_fractional_bridge() -> None:
    lp = solve_lp(options_of(KNAPSACK), [16.0])
    assert lp.bound == pytest.approx(7.5 + 5.5 + 5.5)
    assert lp.fractional == 0


def test_time_limit_is_never_called_optimal() -> None:
    options = random_options(300, 10, 5)
    money = [options.cost.sum() / 100] * 10
    exact = solve_milp(options, money, SolveSettings(60.0, 1e-6, 1))
    bound = solve_lp(options, money).bound
    assert exact.status == "optimal"
    for _ in range(3):
        got = solve_milp(options, money, SolveSettings(1e-9, 1e-4, 1))
        assert got.status == "time_limit"
        assert not got.found
        assert got.plan.chosen.tolist() == []
        assert got.objective == 0.0
        assert got.gap == float("inf")
        assert got.dual_bound == float("inf") or got.dual_bound >= bound - 1e-6
        assert got.dual_bound >= exact.objective - 1e-6


def limit_nodes(monkeypatch: pytest.MonkeyPatch, nodes: int) -> None:
    make = plan_module.new_solver

    def limited() -> Any:
        solver = make()
        solver.setOptionValue("mip_max_nodes", nodes)
        return solver

    monkeypatch.setattr(plan_module, "new_solver", limited)


def test_node_limit_with_a_plan_is_solution_limit_not_optimal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = random_options(60, 10, 3)
    money = [options.cost.sum() / 400] * 10
    exact = solve_milp(options, money, SolveSettings(60.0, 0.0, 1))
    limit_nodes(monkeypatch, 1)
    got = solve_milp(options, money, SolveSettings(60.0, 0.0, 1))
    assert got.status == "solution_limit"
    assert got.found
    assert len(got.plan.chosen) > 0
    assert 0.0 < got.gap < 1.0
    assert got.nodes == 1
    assert got.objective <= exact.objective + 1e-6
    assert got.dual_bound >= exact.objective - 1e-6
    assert got.dual_bound >= got.objective
    assert (plan_spend(options, got.plan, 10) <= np.array(money) + 1e-6).all()


def test_node_limit_before_any_plan_has_no_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = random_options(60, 10, 3)
    money = [options.cost.sum() / 400] * 10
    limit_nodes(monkeypatch, 0)
    got = solve_milp(options, money, SolveSettings(60.0, 0.0, 1))
    assert got.status == "solution_limit"
    assert not got.found
    assert got.plan.chosen.tolist() == []


def test_same_seed_gives_the_same_result() -> None:
    options = random_options(150, 10, 6)
    money = [options.cost.sum() / 60] * 10
    settings = SolveSettings(60.0, 1e-4, 7)
    one = solve_milp(options, money, settings)
    two = solve_milp(options, money, settings)
    assert one.status == two.status == "optimal"
    assert one.plan.chosen.tolist() == two.plan.chosen.tolist()
    assert one.objective == two.objective
    assert one.dual_bound == two.dual_bound
    assert one.nodes == two.nodes


def test_result_is_within_the_gap_of_the_bound() -> None:
    options = random_options(150, 10, 8)
    money = [options.cost.sum() / 60] * 10
    got = solve_milp(options, money, SolveSettings(60.0, 1e-4, 1))
    assert got.status == "optimal"
    assert got.dual_bound >= got.objective - 1e-6
    assert got.gap <= 1e-4


def test_settings_follow_the_assumptions() -> None:
    got = SolveSettings.from_assumptions(Assumptions())
    assert (got.time_limit, got.gap, got.seed) == (300.0, 1e-4, 1)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((0.0, 0.0, 1), "time_limit must be above 0 and finite"),
        ((float("inf"), 0.0, 1), "time_limit must be above 0 and finite"),
        ((float("nan"), 0.0, 1), "time_limit must be above 0 and finite"),
        ((1.0, -1e-9, 1), "gap must be 0 or more and finite"),
        ((1.0, float("nan"), 1), "gap must be 0 or more and finite"),
        ((1.0, 0.0, -1), "seed must be a whole number from 0 to 2147483647"),
        ((1.0, 0.0, 2**31), "seed must be a whole number from 0 to 2147483647"),
        ((1.0, 0.0, True), "seed must be a whole number from 0 to 2147483647"),
    ],
)
def test_settings_reject_bad_values(
    args: tuple[float, float, int], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        SolveSettings(*args)


def test_largest_seed_is_accepted() -> None:
    options = options_of(KNAPSACK)
    got = solve_milp(options, [10.0], SolveSettings(10.0, 0.0, 2**31 - 1))
    assert got.objective == 11.0


def test_solvers_check_their_inputs() -> None:
    with pytest.raises(ValueError, match=re.escape("budgets must be 0 or more")):
        solve_milp(options_of(KNAPSACK), [-1.0], EXACT)
    with pytest.raises(ValueError, match=re.escape("budgets must be 0 or more")):
        solve_lp(options_of(KNAPSACK), [-1.0])
