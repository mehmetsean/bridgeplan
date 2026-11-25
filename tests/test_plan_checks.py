import re
from typing import Any

import numpy as np
import pytest

from bridgeplan.options import Options, Plan, check_menu, make_plan, plan_spend
from solve_helpers import Row, options_of

ROWS: list[Row] = [(0, 0, 1, 8.0, 10.0), (1, 1, 2, 5.0, 5.0), (1, 0, 2, 7.0, 6.0)]


def test_check_menu_returns_the_budgets() -> None:
    money = check_menu(options_of(ROWS), [10, 0.5])
    assert money.tolist() == [10.0, 0.5]


def test_check_menu_accepts_no_options() -> None:
    assert check_menu(options_of([]), [3.0]).tolist() == [3.0]


@pytest.mark.parametrize("money", [[], [[1.0, 2.0]], [float("nan")], [float("inf")]])
def test_check_menu_rejects_bad_budget_shapes(money: list[Any]) -> None:
    with pytest.raises(
        ValueError,
        match=re.escape("budgets must be a non-empty list of finite numbers"),
    ):
        check_menu(options_of(ROWS), money)


def test_check_menu_rejects_a_negative_budget() -> None:
    with pytest.raises(ValueError, match=re.escape("budgets must be 0 or more")):
        check_menu(options_of(ROWS), [5.0, -1.0])


def test_check_menu_rejects_arrays_of_different_length() -> None:
    good = options_of(ROWS)
    bad = Options(good.bridge, good.action, good.year[:2], good.cost, good.benefit)
    with pytest.raises(
        ValueError, match=re.escape("option arrays must have the same length")
    ):
        check_menu(bad, [1.0, 1.0])


def test_check_menu_rejects_a_negative_bridge() -> None:
    with pytest.raises(ValueError, match=re.escape("bridge numbers must be 0 or more")):
        check_menu(options_of([(-1, 0, 1, 1.0, 1.0)]), [1.0])


@pytest.mark.parametrize("year", [0, 3])
def test_check_menu_rejects_a_year_outside_the_budgets(year: int) -> None:
    with pytest.raises(ValueError, match=re.escape("option years must be from 1 to 2")):
        check_menu(options_of([(0, 0, year, 1.0, 1.0)]), [1.0, 1.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("where", ["cost", "benefit"])
def test_check_menu_rejects_non_finite_numbers(bad: float, where: str) -> None:
    row = (0, 0, 1, bad if where == "cost" else 1.0, bad if where == "benefit" else 1.0)
    with pytest.raises(
        ValueError, match=re.escape("costs and benefits must be finite")
    ):
        check_menu(options_of([row]), [1.0])


def test_check_menu_rejects_a_negative_cost() -> None:
    with pytest.raises(ValueError, match=re.escape("costs must be 0 or more")):
        check_menu(options_of([(0, 0, 1, -1.0, 1.0)]), [1.0])


def test_make_plan_sorts_rows_and_adds_benefits() -> None:
    plan = make_plan(options_of(ROWS), [2, 0])
    assert plan.chosen.tolist() == [0, 2]
    assert plan.objective == 16.0


def test_make_plan_with_no_rows_is_worth_zero() -> None:
    plan = make_plan(options_of(ROWS), [])
    assert plan.chosen.tolist() == []
    assert plan.objective == 0.0


def test_plan_spend_adds_cost_by_year() -> None:
    plan = Plan(np.array([0, 1, 2]), 0.0)
    assert plan_spend(options_of(ROWS), plan, 3).tolist() == [8.0, 12.0, 0.0]
