import numpy as np
import pytest

from bridgeplan.metrics_plan import MethodPlan, summarize, treated_curves
from bridgeplan.options import (
    PLAN_YEARS,
    REHAB,
    REPLACE,
    make_plan,
    plan_feasible,
    plan_spend,
)
from bridgeplan.risk import pof
from bridgeplan.safe_text import LIMIT, escape_char, shown
from plan_helpers import chain, down_matrix, effects, plan_table, point
from solve_helpers import options_of

TABLE = plan_table([5, 7], [100.0, 300.0])
MODEL = chain(down_matrix(1.0))
EFFECTS = effects(point(9), point(7))
ROWS = [
    (0, REPLACE, 6, 40.0, 500.0),
    (1, REPLACE, 6, 60.0, 1500.0),
    (1, REHAB, 2, 30.0, 600.0),
]


def test_plain_text_is_kept() -> None:
    assert shown("Bridge 12, deck") == "Bridge 12, deck"
    assert escape_char("a") == "a"


def test_control_and_hidden_characters_are_escaped() -> None:
    assert shown("a\nb\tc") == "a\\u000ab\\u0009c"
    assert shown("x​y") == "x\\u200by"
    assert shown("﻿name") == "\\ufeffname"


def test_characters_above_the_basic_plane_use_the_long_form() -> None:
    assert escape_char("\U000f0000") == "\\U000f0000"
    assert escape_char("\U0001f600") == "\U0001f600"


def test_long_text_is_cut_before_escaping() -> None:
    text = "a" * LIMIT + "\n"
    assert shown(text) == "a" * LIMIT + "..."
    assert shown("abcdef", limit=3) == "abc..."
    assert shown("abc", limit=3) == "abc"


def test_values_that_are_not_text_are_shown_as_text() -> None:
    assert shown(12.5) == "12.5"
    assert shown(None) == "None"


def test_plan_feasible_accepts_a_plan_within_budget() -> None:
    options = options_of(ROWS)
    plan = make_plan(options, [0, 2])
    money = [100.0] * PLAN_YEARS
    assert plan_feasible(options, plan, money)
    assert plan_spend(options, plan, PLAN_YEARS).tolist() == [
        0.0,
        30.0,
        0.0,
        0.0,
        0.0,
        40.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]


def test_plan_feasible_refuses_two_rows_for_one_bridge() -> None:
    options = options_of(ROWS)
    assert not plan_feasible(options, make_plan(options, [1, 2]), [1e6] * 10)


def test_plan_feasible_refuses_spend_over_a_year_budget() -> None:
    options = options_of(ROWS)
    plan = make_plan(options, [0, 1])
    money = [100.0] * PLAN_YEARS
    assert plan_feasible(options, plan, money)
    money[5] = 99.0
    assert not plan_feasible(options, plan, money)


def test_empty_plan_keeps_the_base_curves() -> None:
    options = options_of(ROWS)
    base = pof(MODEL, TABLE, PLAN_YEARS, 2026)
    item = MethodPlan("none", options, make_plan(options, []))
    got = treated_curves(MODEL, TABLE, EFFECTS, item, base, 2026)
    assert np.array_equal(got, base)
    assert got is not base


def test_treated_curves_change_only_the_treated_bridge_from_its_year() -> None:
    options = options_of(ROWS)
    base = pof(MODEL, TABLE, PLAN_YEARS, 2026)
    item = MethodPlan("one", options, make_plan(options, [0]))
    got = treated_curves(MODEL, TABLE, EFFECTS, item, base, 2026)
    assert np.array_equal(got[1], base[1])
    assert np.array_equal(got[0, :5], base[0, :5])
    assert got[0, 5:].tolist() == [0.0] * 5


def test_summarize_hand_values() -> None:
    options = options_of(ROWS)
    curves = np.array([[1.0] * PLAN_YEARS, [0.0] * 5 + [1.0] * 5])
    area = np.array([100.0, 300.0])
    item = MethodPlan("one", options, make_plan(options, [2]))
    got = summarize(item, curves, area, PLAN_YEARS)
    assert got.method == "one"
    assert got.avoided == 600.0
    assert got.per_dollar == 20.0
    assert got.treated == 1
    assert got.share_year10 == 1.0
    assert got.share_mean == pytest.approx(0.625)
    assert got.share.tolist() == [0.25] * 5 + [1.0] * 5


def test_summarize_with_no_spend_has_zero_per_dollar() -> None:
    options = options_of([(0, REPLACE, 1, 0.0, 5.0)])
    curves = np.zeros((1, PLAN_YEARS))
    item = MethodPlan("free", options, make_plan(options, [0]))
    got = summarize(item, curves, np.array([10.0]), PLAN_YEARS)
    assert got.avoided == 5.0
    assert got.per_dollar == 0.0
    assert got.share_mean == 0.0
