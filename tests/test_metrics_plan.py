import re
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.baselines import (
    greedy_ratio,
    likely_rating,
    worst_first,
    worst_first_menu,
)
from bridgeplan.metrics_plan import MethodPlan, PlanMetrics, compare_plans
from bridgeplan.options import (
    PLAN_YEARS,
    REHAB,
    REPLACE,
    Plan,
    base_budget,
    budgets,
    build_options,
    make_plan,
    prune,
)
from bridgeplan.plan import SolveSettings, solve_milp
from bridgeplan.plan_inputs import load_unit_costs, replace_cost
from plan_helpers import chain, down_matrix, effects, plan_table, point
from solve_helpers import options_of

COSTS = load_unit_costs()
EXACT = SolveSettings(time_limit=60.0, gap=0.0, seed=1)
TOL = 1e-6

# Hand worked, two bridges
TABLE = plan_table([5, 7], [100.0, 300.0])
MODEL = chain(down_matrix(1.0))
EFFECTS = effects(point(9), point(7))
ROWS = [
    (0, REPLACE, 6, 40.0, 500.0),
    (1, REPLACE, 6, 60.0, 1500.0),
    (1, REHAB, 2, 30.0, 600.0),
    (1, REPLACE, 2, 80.0, 1200.0),
]


def run(chosen: list[int], tail: int = 0) -> list[PlanMetrics]:
    """Rating drops one step a year and stays at 0.

    Bridge 0 has rating 5 and area 100, poor in every year. Bridge 1 has
    rating 7 and area 300, poor from year 3. A replacement gives rating 9 and
    an overhaul gives rating 7. Rows are (bridge, action, year, cost, benefit).
    """
    options = options_of(ROWS)
    item = MethodPlan("plan", options, make_plan(options, chosen))
    return compare_plans(MODEL, TABLE, EFFECTS, 2026, tail, [item])


def test_do_nothing_hand_values() -> None:
    got = run([])[0]
    assert got.method == "do_nothing"
    assert got.avoided == 0.0
    assert got.per_dollar == 0.0
    assert got.spend.tolist() == [0.0] * 10
    assert got.treated == 0
    assert got.share_year10 == 1.0
    assert got.share_mean == pytest.approx(0.85)


def test_two_replacements_hand_values() -> None:
    got = run([0, 1])[1]
    assert got.avoided == 2000.0
    assert got.per_dollar == 20.0
    assert got.spend.tolist() == [0.0] * 5 + [100.0] + [0.0] * 4
    assert got.treated == 2
    assert got.share_year10 == 0.0
    assert got.share_mean == pytest.approx(0.35)


def test_yearly_shares_hand_values() -> None:
    none, both = run([])[0], run([0, 1])[1]
    assert none.share.tolist() == [0.25, 0.25] + [1.0] * 8
    assert both.share.tolist() == [0.25, 0.25, 1.0, 1.0, 1.0] + [0.0] * 5
    assert both.share[-1] == both.share_year10
    assert none.share.mean() == pytest.approx(none.share_mean)


def test_one_overhaul_hand_values() -> None:
    got = run([2])[1]
    assert got.avoided == 600.0
    assert got.per_dollar == 20.0
    assert got.spend.tolist() == [0.0, 30.0] + [0.0] * 8
    assert got.treated == 1
    assert got.share_year10 == 1.0
    assert got.share_mean == pytest.approx(0.7)


def test_replacement_in_year_two_leaves_year_ten_poor() -> None:
    got = run([3])[1]
    assert got.share_year10 == 1.0
    assert got.share_mean == pytest.approx((1000 + 300 * 4) / 4000)


def test_tail_years_with_a_plan_hand_values() -> None:
    got = run([0, 1], tail=5)[1]
    assert got.avoided == 2000.0
    assert got.share_year10 == 0.0
    assert got.share_mean == pytest.approx(8.5 / 15)
    assert run([], tail=5)[0].share_mean == pytest.approx(0.9)
    gain = (0.9 - 8.5 / 15) * 400 * 15
    assert got.avoided == pytest.approx(gain)


def test_a_plan_with_two_rows_for_one_bridge_is_refused() -> None:
    with pytest.raises(
        ValueError, match=re.escape("a plan holds two options for one bridge")
    ):
        run([2, 3])


def test_a_wrong_objective_is_refused() -> None:
    options = options_of(ROWS)
    bad = Plan(np.array([0, 1]), 1999.0)
    item = MethodPlan("bad", options, bad)
    with pytest.raises(
        ValueError, match=re.escape("plan objective does not match its option rows")
    ):
        compare_plans(MODEL, TABLE, EFFECTS, 2026, 0, [item])


def test_negative_tail_is_refused() -> None:
    with pytest.raises(ValueError, match=re.escape("tail_years must be 0 or more")):
        run([], tail=-1)


@pytest.mark.parametrize("area", [[], [0.0, 0.0]])
def test_no_deck_area_is_refused(area: list[float]) -> None:
    table = plan_table([5, 7][: len(area)], area)
    with pytest.raises(
        ValueError, match=re.escape("total deck area must be above 0 and finite")
    ):
        compare_plans(MODEL, table, EFFECTS, 2026, 0, [])


BAD_ROWS = [
    ((0, 0, 0, 1.0, 1.0), "option years must be from 1 to 10"),
    ((0, 0, 11, 1.0, 1.0), "option years must be from 1 to 10"),
    ((0, 2, 1, 1.0, 1.0), "actions must be 0 or 1"),
    ((0, 0, 1, -1.0, 1.0), "costs must be 0 or more"),
    ((0, 0, 1, float("nan"), 1.0), "costs and benefits must be finite"),
    ((0, 0, 1, float("inf"), 1.0), "costs and benefits must be finite"),
]


@pytest.mark.parametrize(("row", "message"), BAD_ROWS)
def test_bad_option_rows_are_refused(
    row: tuple[int, int, int, float, float], message: str
) -> None:
    options = options_of([row])
    item = MethodPlan("bad", options, make_plan(options, [0]))
    with pytest.raises(ValueError, match=re.escape(message)):
        compare_plans(MODEL, TABLE, EFFECTS, 2026, 0, [item])


@pytest.mark.parametrize("chosen", [np.array([0.0]), np.array([[0]]), np.array([True])])
def test_a_bad_chosen_array_is_refused(chosen: np.ndarray) -> None:
    options = options_of(ROWS)
    item = MethodPlan("bad", options, Plan(chosen, 500.0))
    with pytest.raises(
        ValueError,
        match=re.escape("chosen must be a 1-D array of whole numbers"),
    ):
        compare_plans(MODEL, TABLE, EFFECTS, 2026, 0, [item])


def test_a_plan_beyond_the_table_is_refused() -> None:
    options = options_of([(2, REPLACE, 6, 1.0, 1.0)])
    item = MethodPlan("far", options, make_plan(options, [0]))
    with pytest.raises(
        ValueError, match=re.escape("a chosen option names a bridge beyond n_bridges")
    ):
        compare_plans(MODEL, TABLE, EFFECTS, 2026, 0, [item])


def test_a_plan_with_no_spend_has_zero_per_dollar() -> None:
    options = options_of([(0, REPLACE, 6, 0.0, 500.0)])
    item = MethodPlan("free", options, make_plan(options, [0]))
    got = compare_plans(MODEL, TABLE, EFFECTS, 2026, 0, [item])[1]
    assert got.per_dollar == 0.0
    assert got.avoided == 500.0


def test_tail_years_widen_the_horizon_mean() -> None:
    got = compare_plans(MODEL, TABLE, EFFECTS, 2026, 5, [])[0]
    assert got.share_year10 == 1.0
    assert got.share_mean == pytest.approx((0.25 * 2 + 1.0 * 13) / 15)


def test_needs_deck_area() -> None:
    table = plan_table([5], [1.0])
    bad = replace(table, deck_area=None)
    with pytest.raises(ValueError, match=re.escape("table needs deck_area")):
        compare_plans(MODEL, bad, EFFECTS, 2026, 0, [])


@st.composite
def cases(draw: st.DrawFn) -> tuple[list[int], list[float], float, float, int]:
    n = draw(st.integers(1, 4))
    rating = draw(st.lists(st.integers(0, 9), min_size=n, max_size=n))
    area = draw(st.lists(st.integers(1, 5), min_size=n, max_size=n))
    level = draw(st.sampled_from([0.25, 0.5, 1.0, 2.0]))
    tail = draw(st.sampled_from([0, 3]))
    rate = draw(st.sampled_from([0.1, 0.5, 1.0]))
    return rating, [float(a) * 50 for a in area], level, rate, tail


@given(cases())
@settings(max_examples=40, deadline=None)
def test_milp_leads_every_method_and_spend_fits_the_budget(
    case: tuple[list[int], list[float], float, float, int],
) -> None:
    rating, area, level, rate, tail = case
    table = plan_table(rating, area)
    assert table.deck_area is not None
    assert table.nhs is not None
    assert table.state is not None
    model = chain(down_matrix(rate))
    options = build_options(model, table, EFFECTS, COSTS, 2026, tail, 0.68)
    menu = prune(options)
    full = replace_cost(table.deck_area, COSTS, table.state, table.nhs)
    money = budgets(base_budget(full, table.rating), level).tolist()
    shown = likely_rating(model, table, 2026, PLAN_YEARS)
    milp = solve_milp(menu, money, EXACT)
    assert milp.status == "optimal"
    worst = worst_first(options, money, shown, table.deck_area)
    worst_menu = worst_first_menu(menu, money, shown, table.deck_area)
    items = [
        MethodPlan("milp", menu, milp.plan),
        MethodPlan("worst_first", options, worst),
        MethodPlan("worst_first_menu", menu, worst_menu),
        MethodPlan("greedy", menu, greedy_ratio(menu, money)),
    ]
    got = compare_plans(model, table, EFFECTS, 2026, tail, items)
    assert [g.method for g in got] == ["do_nothing", *[i.name for i in items]]
    total_area = float(table.deck_area.sum())
    for g in got:
        assert got[1].avoided >= g.avoided - TOL
        assert all(float(s) <= m + TOL for s, m in zip(g.spend, money, strict=True))
        assert 0.0 <= g.share_year10 <= 1.0 + TOL
        gain = (got[0].share_mean - g.share_mean) * total_area * (PLAN_YEARS + tail)
        assert g.avoided == pytest.approx(gain, abs=TOL, rel=1e-6)
