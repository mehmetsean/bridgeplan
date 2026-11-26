import re
from dataclasses import replace

import numpy as np
import pytest

from bridgeplan import panel, plan_run
from bridgeplan.markov import FIXED_500
from bridgeplan.options import need_plan_fields
from bridgeplan.risk import REHAB_FALLBACK, REPLACE_FALLBACK, action_effects
from bridgeplan.types import NARROW, Counts, Panel
from outputs_helpers import COSTS, SMALL, small_parts, small_result, tiny_panel

ROWS = [
    (0, 2020, 6, 6, 2020),
    (0, 2024, 6, 5, 2025),
    (1, 2018, 6, 7, 2019),
    (2, 2023, 3, 8, 2025),
    (2, 2025, 3, 7, 2025),
]


def hand_panel() -> Panel:
    names = [("01", "A"), ("01", "B"), ("02", "C")]
    arrays = {}
    for k, dtype in NARROW.items():
        arrays[k] = np.zeros(len(ROWS), dtype=dtype)
    for i, (b, y, m, r, f) in enumerate(ROWS):
        arrays["bridge"][i] = b
        arrays["year"][i] = y
        arrays["month"][i] = m
        arrays["rating"][i] = r
        arrays["file_year"][i] = f
        arrays["year_built"][i] = 1990
        arrays["length"][i] = 100
        arrays["deck_width"][i] = 50
    return panel.from_columns(names, arrays, Counts({}), 1.0, None)


def test_portfolio_keeps_bridges_in_the_last_file_at_their_latest_inspection() -> None:
    table, keys = plan_run.portfolio(hand_panel(), 2026)
    assert [(k.state, k.structure) for k in keys] == [("01", "A"), ("02", "C")]
    assert table.rating.tolist() == [5, 7]
    assert table.year.tolist() == [2024, 2025]
    assert len(table) == 2


def test_portfolio_leaves_out_bridges_in_a_state_without_a_unit_cost() -> None:
    only_first = replace(
        COSTS,
        names={"01": "Alabama"},
        nhs={"01": 246},
        non_nhs={"01": 215},
    )
    table, keys = plan_run.portfolio(hand_panel(), 2026, only_first)
    assert [(k.state, k.structure) for k in keys] == [("01", "A")]
    assert table.rating.tolist() == [5]
    assert need_plan_fields(table)[2].tolist() == [b"01"]


def test_portfolio_ignores_inspections_from_the_start_year_on() -> None:
    table, keys = plan_run.portfolio(hand_panel(), 2025)
    assert [k.structure for k in keys] == ["A", "C"]
    assert table.rating.tolist() == [5, 8]
    assert table.year.tolist() == [2024, 2023]


def test_the_plan_beats_or_matches_every_baseline_and_stays_in_budget() -> None:
    result = small_result()
    by_name = {r.metrics.method: r.metrics for r in result.rows}
    assert list(by_name) == [
        "do_nothing",
        "worst_first",
        "worst_first_menu",
        "greedy_ratio",
        "milp",
    ]
    assert result.milp.status == "optimal"
    assert by_name["do_nothing"].avoided == 0.0
    for name in ("worst_first", "worst_first_menu", "greedy_ratio"):
        assert by_name["milp"].avoided >= by_name[name].avoided - 1e-6
    assert by_name["milp"].avoided <= result.milp.lp_bound + 1e-6
    assert result.milp.fractional <= 10
    for item in result.rows:
        assert (item.metrics.spend <= result.yearly_budget * (1 + 1e-9)).all()
    assert by_name["milp"].avoided > 0


def test_a_zero_budget_level_is_refused() -> None:
    with pytest.raises(ValueError, match=re.escape("level must be above 0")):
        small_result(level=0.0)


def test_an_empty_panel_is_refused() -> None:
    empty = panel.empty_panel(1.0, None, Counts({}))
    with pytest.raises(ValueError, match=re.escape("the panel has no inspections")):
        plan_run.run_analysis(empty, SMALL, 1.0, COSTS)


def test_action_fallbacks_come_from_the_assumptions() -> None:
    data = tiny_panel()
    tr = panel.transitions(data, "main")
    got = action_effects(tr, 10**9, None, 3, 2)
    assert got.replace.probs[3] == 1.0
    assert got.rehab.probs[2] == 1.0
    default = action_effects(tr, 10**9)
    assert default.replace.probs[REPLACE_FALLBACK] == 1.0
    assert default.rehab.probs[REHAB_FALLBACK] == 1.0


def test_run_analysis_on_real_sample_rows() -> None:
    a = replace(SMALL, min_cases=1, seed=3)
    result = plan_run.run_analysis(tiny_panel(), a, 1.0, COSTS, FIXED_500)
    assert len(result.keys) > 10
    assert result.assumptions.seed == 3
    assert result.milp.found
    assert dict(result.fixed)["em_steps"] == "fixed, at most 500"
    assert result.start_year == 2026
    assert len(result.rows) == 5


def test_a_table_without_deck_area_is_refused() -> None:
    model, table, keys, fx = small_parts()
    bare = replace(table, deck_area=None)
    with pytest.raises(ValueError, match=re.escape("table needs deck_area, nhs and")):
        plan_run.analyse(model, bare, keys, fx, COSTS, SMALL, 1.0, 2026)


def test_the_yearly_budget_is_the_budget_of_every_year() -> None:
    result = small_result()
    base = result.yearly_budget / 1.0
    assert base > 0
    again = small_result(level=0.5)
    assert again.yearly_budget == pytest.approx(base * 0.5)
    for item in again.rows:
        assert (item.metrics.spend <= again.yearly_budget * (1 + 1e-9)).all()


def test_a_budget_that_changes_by_year_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plan_run, "budgets", lambda base, level: np.arange(1.0, 11.0))
    with pytest.raises(
        ValueError, match=re.escape("budgets must be the same in every")
    ):
        small_result()
