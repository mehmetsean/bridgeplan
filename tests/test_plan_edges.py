import re
from typing import Any

import highspy
import numpy as np
import pytest

from bridgeplan.baselines import greedy_ratio, worst_first, worst_first_menu
from bridgeplan.options import Plan, check_menu, fits, make_plan, plan_feasible
from bridgeplan.plan import SolveSettings, status_name
from solve_helpers import full_options, options_of

BIG = 1e15
OVER = float(np.nextafter(BIG, np.inf))
SEED_MESSAGE = "seed must be a whole number from 0 to 2147483647"
EXPECTED_STATUS = {
    "kNotset": "stopped",
    "kLoadError": "error",
    "kModelError": "error",
    "kPresolveError": "error",
    "kSolveError": "error",
    "kPostsolveError": "error",
    "kModelEmpty": "model_empty",
    "kOptimal": "optimal",
    "kInfeasible": "infeasible",
    "kUnboundedOrInfeasible": "unbounded_or_infeasible",
    "kUnbounded": "unbounded",
    "kObjectiveBound": "objective_bound",
    "kObjectiveTarget": "objective_target",
    "kTimeLimit": "time_limit",
    "kIterationLimit": "iteration_limit",
    "kUnknown": "stopped",
    "kSolutionLimit": "solution_limit",
    "kInterrupt": "interrupted",
    "kMemoryLimit": "memory_limit",
    "kHighsInterrupt": "interrupted",
}


def test_fits_on_both_sides_of_the_relative_edge() -> None:
    assert fits(1.0, 1.0)
    assert fits(1.0 + 0.5e-9, 1.0)
    assert not fits(1.0 + 2e-9, 1.0)
    assert fits(1e-12 * (1 + 0.5e-9), 1e-12)
    assert not fits(1e-12 * (1 + 2e-9), 1e-12)
    assert fits(0.0, 0.0)
    assert not fits(1e-12, 0.0)
    assert fits(1e9 * (1 + 0.5e-9), 1e9)
    assert not fits(1e9 * (1 + 2e-9), 1e9)


def test_float_noise_in_spend_is_feasible() -> None:
    options = options_of([(0, 0, 1, 0.1, 1.0), (1, 0, 1, 0.2, 1.0)])
    plan = make_plan(options, [0, 1])
    assert 0.1 + 0.2 > 0.3
    assert plan_feasible(options, plan, [0.3])
    assert not plan_feasible(options, plan, [0.3 - 1e-6])


def test_plan_feasible_rejects_two_rows_of_one_bridge() -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0), (0, 1, 1, 1.0, 1.0)])
    assert not plan_feasible(options, make_plan(options, [0, 1]), [10.0])
    assert plan_feasible(options, make_plan(options, [1]), [10.0])


def test_plan_feasible_accepts_the_empty_plan() -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0)])
    empty = Plan(np.array([], dtype=np.int64), 0.0)
    assert plan_feasible(options, empty, [0.0])


@pytest.mark.parametrize(("second_cost", "taken"), [(0.2, 2), (0.2 + 1e-6, 1)])
def test_greedy_takes_a_cost_equal_to_the_money_left(
    second_cost: float, taken: int
) -> None:
    options = options_of([(0, 0, 1, 0.1, 10.0), (1, 0, 1, second_cost, 15.0)])
    assert 0.3 - 0.1 < 0.2
    got = greedy_ratio(options, [0.3])
    assert len(got.chosen) == taken


def pair_options(second_cost: float) -> Any:
    cost = np.full((2, 1, 2), 100.0)
    cost[0, 0] = [0.1, second_cost]
    benefit = np.full((2, 1, 2), 5.0)
    return full_options(cost, benefit, 2, 1)


@pytest.mark.parametrize(("second_cost", "taken"), [(0.2, 2), (0.2 + 1e-6, 1)])
def test_worst_first_takes_a_cost_equal_to_the_money_left(
    second_cost: float, taken: int
) -> None:
    options = pair_options(second_cost)
    rating = np.array([[3], [3]])
    area = np.array([20.0, 10.0])
    assert len(worst_first(options, [0.3], rating, area).chosen) == taken
    assert len(worst_first_menu(options, [0.3], rating, area).chosen) == taken


def test_a_zero_cost_row_fits_after_the_money_is_used() -> None:
    options = options_of([(0, 0, 1, 0.3, 10.0), (1, 0, 1, 0.0, 1.0)])
    assert len(greedy_ratio(options, [0.1 + 0.2]).chosen) == 2


def test_budget_cap_edge() -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0)])
    assert check_menu(options, [BIG]).tolist() == [BIG]
    with pytest.raises(ValueError, match=re.escape("budgets must be at most 1e+15")):
        check_menu(options, [1.0, OVER])


def test_cost_cap_edge() -> None:
    assert len(check_menu(options_of([(0, 0, 1, BIG, 1.0)]), [1.0])) == 1
    with pytest.raises(ValueError, match=re.escape("costs must be at most 1e+15")):
        check_menu(options_of([(0, 0, 1, OVER, 1.0)]), [1.0])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_benefit_cap_edge(sign: float) -> None:
    assert len(check_menu(options_of([(0, 0, 1, 1.0, sign * BIG)]), [1.0])) == 1
    bad = options_of([(0, 0, 1, 1.0, sign * OVER)])
    with pytest.raises(
        ValueError, match=re.escape("benefits must be within 1e+15 of 0")
    ):
        check_menu(bad, [1.0])


@pytest.mark.parametrize("seed", [1.0, np.int64(1), np.int32(1), "1", None])
def test_seed_must_be_a_python_int(seed: Any) -> None:
    with pytest.raises(ValueError, match=re.escape(SEED_MESSAGE)):
        SolveSettings(1.0, 0.0, seed)


def test_status_table_has_every_highs_member() -> None:
    members = highspy.HighsModelStatus.__members__
    assert set(members) == set(EXPECTED_STATUS)
    for name, member in members.items():
        assert status_name(member) == EXPECTED_STATUS[name]


def test_only_optimal_is_called_optimal() -> None:
    names = [status_name(m) for m in highspy.HighsModelStatus.__members__.values()]
    assert names.count("optimal") == 1
    assert status_name(highspy.HighsModelStatus.kTimeLimit) == "time_limit"
