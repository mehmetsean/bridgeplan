import re
from dataclasses import replace

import numpy as np
import pytest

from bridgeplan.baselines import (
    greedy_ratio,
    likely_rating,
    worst_first,
    worst_first_menu,
)
from bridgeplan.options import Options, plan_spend, prune
from plan_helpers import chain, down_matrix, plan_table
from solve_helpers import Row, full_options, options_of, triples

FULL_COST = np.array([8.0, 12.0, 18.0, 24.0])
RATING = np.array([[3, 3], [5, 4], [6, 6], [8, 5]])
AREA = np.array([10.0, 20.0, 30.0, 40.0])
MONEY = [20.0, 15.0]


def rows_of(options: Options) -> list[Row]:
    return [
        (int(b), int(a), int(y), float(c), float(g))
        for b, a, y, c, g in zip(
            options.bridge,
            options.action,
            options.year,
            options.cost,
            options.benefit,
            strict=True,
        )
    ]


def worst_options() -> Options:
    cost = np.zeros((2, 2, 4))
    benefit = np.zeros((2, 2, 4))
    for year in (1, 2):
        cost[0, year - 1] = FULL_COST
        cost[1, year - 1] = FULL_COST / 2
        benefit[0, year - 1] = FULL_COST * 2 - year
        benefit[1, year - 1] = FULL_COST / 2 * 1.5 - year
    return full_options(cost, benefit, 4, 2)


def test_worst_first_has_the_hand_plan() -> None:
    options = worst_options()
    got = worst_first(options, MONEY, RATING, AREA)
    assert triples(options, got.chosen.tolist()) == {(0, 0, 1), (1, 1, 1), (3, 1, 2)}
    assert got.objective == (8 * 2 - 1) + (6 * 1.5 - 1) + (12 * 1.5 - 2)
    assert plan_spend(options, got, 2).tolist() == [8.0 + 6.0, 12.0]


def test_worst_first_menu_has_the_hand_plan() -> None:
    options = worst_options()
    got = worst_first_menu(options, MONEY, RATING, AREA)
    assert triples(options, got.chosen.tolist()) == {(0, 0, 1), (1, 0, 1)}
    assert got.objective == (8 * 2 - 1) + (12 * 2 - 1)


def test_menu_variant_skips_a_bridge_year_with_no_option() -> None:
    options = worst_options()
    keep = ~((options.bridge == 1) & (options.year == 1))
    menu = Options(*(a[keep] for a in (
        options.bridge, options.action, options.year, options.cost, options.benefit
    )))  # fmt: skip
    got = worst_first_menu(menu, MONEY, RATING, AREA)
    assert triples(menu, got.chosen.tolist()) == {(0, 0, 1), (1, 0, 2)}
    assert got.objective == (8 * 2 - 1) + (12 * 2 - 2)


def test_menu_variant_ignores_options_without_benefit() -> None:
    menu = options_of([(0, 0, 1, 5.0, 0.0), (0, 1, 1, 9.0, 4.0)])
    got = worst_first_menu(menu, [10.0], np.array([[3]]), np.array([1.0]))
    assert got.chosen.tolist() == [1]


def test_worst_first_scores_options_the_menu_dropped() -> None:
    full = full_options(
        np.array([[[5.0]], [[6.0]]]), np.array([[[3.0]], [[2.0]]]), 1, 1
    )
    menu = prune(full)
    assert menu.action.tolist() == [0]
    rating = np.array([[5]])
    area = np.array([1.0])
    assert worst_first(full, [10.0], rating, area).objective == 2.0
    assert worst_first_menu(menu, [10.0], rating, area).objective == 3.0


@pytest.mark.parametrize(
    ("area", "bridge"),
    [([10.0, 30.0, 30.0], 1), ([30.0, 30.0, 10.0], 0), ([10.0, 20.0, 30.0], 2)],
)
def test_worst_first_breaks_rating_ties_by_area_then_key(
    area: list[float], bridge: int
) -> None:
    cost = np.full((2, 1, 3), 5.0)
    options = full_options(cost, np.full((2, 1, 3), 1.0), 3, 1)
    got = worst_first(options, [5.0], np.full((3, 1), 5), np.array(area))
    assert triples(options, got.chosen.tolist()) == {(bridge, 1, 1)}


def test_worst_first_orders_by_rating_before_area() -> None:
    cost = np.full((2, 1, 2), 5.0)
    options = full_options(cost, np.full((2, 1, 2), 1.0), 2, 1)
    got = worst_first(options, [5.0], np.array([[6], [4]]), np.array([99.0, 1.0]))
    assert triples(options, got.chosen.tolist()) == {(1, 0, 1)}


def test_worst_first_skips_a_bridge_that_does_not_fit_and_goes_on() -> None:
    cost = np.array([[[9.0, 3.0]], [[9.0, 3.0]]])
    options = full_options(cost, np.full((2, 1, 2), 1.0), 2, 1)
    got = worst_first(options, [5.0], np.array([[5], [6]]), np.array([1.0, 1.0]))
    assert triples(options, got.chosen.tolist()) == {(1, 1, 1)}


def test_worst_first_leaves_good_bridges_alone() -> None:
    options = full_options(np.ones((2, 1, 1)), np.ones((2, 1, 1)), 1, 1)
    got = worst_first(options, [9.0], np.array([[7]]), np.array([1.0]))
    assert got.chosen.tolist() == []
    assert got.objective == 0.0


def test_rating_four_is_replaced_and_five_is_rehabilitated() -> None:
    options = full_options(np.ones((2, 1, 2)), np.ones((2, 1, 2)), 2, 1)
    got = worst_first(options, [9.0], np.array([[4], [5]]), np.array([1.0, 1.0]))
    assert triples(options, got.chosen.tolist()) == {(0, 0, 1), (1, 1, 1)}


def test_rating_six_is_the_last_one_treated() -> None:
    options = full_options(np.ones((2, 1, 2)), np.ones((2, 1, 2)), 2, 1)
    got = worst_first(options, [9.0], np.array([[6], [7]]), np.array([1.0, 1.0]))
    assert triples(options, got.chosen.tolist()) == {(0, 1, 1)}


def test_worst_first_needs_every_option() -> None:
    options = worst_options()
    message = "options must hold every bridge, action and year once"
    short = options_of(rows_of(options)[:-1])
    with pytest.raises(ValueError, match=re.escape(message)):
        worst_first(short, MONEY, RATING, AREA)
    swapped = rows_of(options)
    swapped[0] = (*swapped[1][:3], *swapped[0][3:])
    with pytest.raises(ValueError, match=re.escape(message)):
        worst_first(options_of(swapped), MONEY, RATING, AREA)
    extra = options_of([*rows_of(options), rows_of(options)[0]])
    with pytest.raises(ValueError, match=re.escape(message)):
        worst_first(extra, MONEY, RATING, AREA)


def test_worst_first_checks_actions_shapes_and_bridges() -> None:
    options = worst_options()
    odd = replace(options, action=options.action + 1)
    with pytest.raises(ValueError, match=re.escape("actions must be 0 or 1")):
        worst_first(odd, MONEY, RATING, AREA)
    with pytest.raises(
        ValueError, match=re.escape("rating must have shape (bridges, years)")
    ):
        worst_first(options, MONEY, RATING[:, :1], AREA)
    with pytest.raises(
        ValueError, match=re.escape("an option names a bridge beyond the area list")
    ):
        worst_first_menu(options, MONEY, RATING[:3], AREA[:3])


def test_baselines_accept_no_options() -> None:
    nothing = options_of([])
    got = worst_first_menu(
        nothing, [5.0], np.zeros((0, 1), dtype=np.int64), np.zeros(0)
    )
    assert got.chosen.tolist() == []
    assert greedy_ratio(nothing, [5.0]).objective == 0.0
    assert (
        worst_first(
            nothing, [5.0], np.zeros((0, 1), dtype=np.int64), np.zeros(0)
        ).chosen.tolist()
        == []
    )


TWO_YEARS: list[Row] = [
    (0, 0, 1, 8.0, 10.0),
    (0, 1, 1, 4.0, 6.0),
    (0, 0, 2, 8.0, 9.0),
    (1, 0, 1, 6.0, 7.0),
    (1, 1, 2, 5.0, 5.0),
    (2, 1, 1, 5.0, 4.0),
    (2, 0, 2, 7.0, 8.0),
]


def test_greedy_has_the_hand_plan() -> None:
    options = options_of(TWO_YEARS)
    got = greedy_ratio(options, [10.0, 10.0])
    assert got.chosen.tolist() == [1, 3, 6]
    assert got.objective == 6.0 + 7.0 + 8.0


def test_greedy_can_miss_the_best_plan() -> None:
    options = options_of(
        [(0, 0, 1, 6.0, 7.5), (1, 0, 1, 5.0, 5.5), (2, 0, 1, 5.0, 5.5)]
    )
    got = greedy_ratio(options, [10.0])
    assert got.chosen.tolist() == [0]
    assert got.objective == 7.5


def test_greedy_takes_a_free_option_first() -> None:
    options = options_of([(0, 0, 1, 4.0, 5.0), (1, 0, 1, 0.0, 1.0)])
    got = greedy_ratio(options, [4.0])
    assert got.chosen.tolist() == [0, 1]


def test_greedy_ignores_options_without_benefit() -> None:
    options = options_of(
        [(0, 0, 1, 1.0, 0.0), (1, 0, 1, 1.0, -2.0), (2, 0, 1, 1.0, 1.0)]
    )
    assert greedy_ratio(options, [9.0]).chosen.tolist() == [2]


def test_greedy_breaks_equal_ratios_by_row() -> None:
    options = options_of([(0, 0, 1, 2.0, 4.0), (1, 0, 1, 1.0, 2.0)])
    assert greedy_ratio(options, [2.0]).chosen.tolist() == [0]


def test_greedy_uses_one_row_per_bridge() -> None:
    options = options_of([(0, 0, 1, 1.0, 3.0), (0, 1, 2, 1.0, 2.0)])
    assert greedy_ratio(options, [5.0, 5.0]).chosen.tolist() == [0]


def test_likely_rating_follows_the_chain() -> None:
    table = plan_table([9], [1.0], year=2025)
    got = likely_rating(chain(down_matrix(0.5)), table, 2026, 4)
    assert got.tolist() == [[8, 8, 7, 7]]


def test_likely_rating_waits_for_the_start_year() -> None:
    base = plan_table([9, 9], [1.0, 1.0])
    table = replace(base, year=np.array([2025, 2027]))
    got = likely_rating(chain(down_matrix(0.5)), table, 2028, 2)
    assert got.tolist() == [[7, 7], [8, 8]]


def test_likely_rating_refuses_a_bridge_inspected_at_the_start_year() -> None:
    table = plan_table([9], [1.0], year=2026)
    with pytest.raises(
        ValueError, match=re.escape("a bridge was inspected in or after start_year")
    ):
        likely_rating(chain(down_matrix(0.5)), table, 2026, 2)
