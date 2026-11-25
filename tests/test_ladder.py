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


def budget_for(options: Options, n: int, percent: int, years: int = 3) -> list[float]:
    return [percent / 100 * n * 5.5] * years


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
    keep = ladder.fixing_keep(lp, greedy.objective)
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
    keep = ladder.fixing_keep(lp, 180.0)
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


def test_the_ladder_is_repeatable() -> None:
    options = random_options(12, 3, 3)
    budget = [float(options.cost.sum() * 0.04)] * 3
    one = ladder.solve_ladder(options, budget, EXACT)
    two = ladder.solve_ladder(options, budget, EXACT)
    assert one.plan.chosen.tolist() == two.plan.chosen.tolist()
    assert one.objective == two.objective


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


TIE_ROWS = [
    (0, 0, 1, 8.0, 11.0),
    (1, 0, 1, 7.0, 11.0),
    (2, 0, 1, 7.0, 2.0),
    (3, 0, 1, 7.0, 4.0),
    (0, 1, 1, 8.0, 6.0),
    (1, 1, 1, 3.0, 10.0),
]


def test_a_cut_that_is_too_strong_would_drop_the_optimum() -> None:
    options = options_of(TIE_ROWS)
    budget = [7.0]
    greedy = greedy_ratio(options, budget)
    assert greedy.objective == 10.0
    assert brute_force(options, budget) == 11.0
    lp = solve_lp(options, budget)
    keep = ladder.fixing_keep(lp, greedy.objective)
    assert keep[1]
    stronger = greedy.objective + 0.3 * (lp.bound - greedy.objective)
    assert not ladder.fixing_keep(lp, stronger)[1]
    assert brute_force(pick(options, keep), budget) == 11.0
    found = ladder.solve_ladder(options, budget, EXACT)
    assert found.objective == 11.0
    assert found.plan.chosen.tolist() == [1]


@given(st.integers(0, 10_000), st.integers(8, 15), st.integers(5, 50))
@settings(max_examples=40, deadline=None)
def test_fixing_keeps_the_optimum_on_larger_menus(
    seed: int, n: int, percent: int
) -> None:
    options = random_options(n, 3, seed)
    budget = budget_for(options, n, percent)
    greedy = greedy_ratio(options, budget)
    keep = ladder.fixing_keep(solve_lp(options, budget), greedy.objective)
    keep[greedy.chosen] = True
    assert solve_milp(pick(options, keep), budget, EXACT).objective == pytest.approx(
        solve_milp(options, budget, EXACT).objective, abs=1e-6
    )


def test_fixing_removes_rows_on_seeded_menus() -> None:
    removed = 0
    for seed in range(20):
        options = random_options(15, 3, seed)
        budget = budget_for(options, 15, 20)
        lp = solve_lp(options, budget)
        keep = ladder.fixing_keep(lp, greedy_ratio(options, budget).objective)
        removed += int((~keep).sum())
    assert removed > 0


def stage_timeout_first(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    real = ladder.run_milp
    limits: list[float] = []

    def fake(
        options: Options,
        money: np.ndarray,
        start: np.ndarray,
        settings: SolveSettings,
        limit: float,
    ) -> ladder.Stage:
        limits.append(limit)
        if len(limits) == 1:
            return ladder.Stage("time_limit", start, math.inf, 0)
        return real(options, money, start, settings, limit)

    monkeypatch.setattr(ladder, "run_milp", fake)
    return limits


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_step_four_gives_a_valid_bound_when_step_three_times_out(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    options = random_options(12, 3, seed)
    budget = budget_for(options, 12, 25)
    best = solve_milp(options, budget, EXACT).objective
    greedy = greedy_ratio(options, budget)
    stage_timeout_first(monkeypatch)
    found = ladder.solve_ladder(options, budget, SolveSettings(60.0, 0.0, 0))
    assert found.step == "fix_and_solve"
    assert found.heuristic
    assert found.status == "time_limit"
    assert plan_feasible(options, found.plan, budget)
    assert found.dual_bound >= best - 1e-6
    assert found.dual_bound >= found.objective >= greedy.objective
    assert found.objective <= best + 1e-6
    assert found.gap >= 0


def test_the_shares_of_the_time_left_use_a_fake_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([0.0, 1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(ladder, "perf_counter", lambda: next(ticks))
    limits = stage_timeout_first(monkeypatch)
    options = random_options(8, 3, 1)
    ladder.solve_ladder(
        options, budget_for(options, 8, 25), SolveSettings(100.0, 0.0, 0)
    )
    assert limits == [pytest.approx(0.7 * 98.0), pytest.approx(0.9 * 97.0)]


def test_a_used_up_clock_returns_the_greedy_plan_with_the_lp_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(ladder, "perf_counter", lambda: float(next(clock)))
    options = random_options(12, 3, 4)
    budget = budget_for(options, 12, 25)
    found = ladder.solve_ladder(options, budget, SolveSettings(1.0, 0.0, 0))
    greedy = greedy_ratio(options, budget)
    lp = solve_lp(options, budget)
    assert found.status == "time_limit"
    assert found.heuristic
    assert found.objective >= greedy.objective
    assert plan_feasible(options, found.plan, budget)
    assert found.dual_bound == pytest.approx(lp.bound)


def test_a_missing_lp_result_gives_a_nan_bound_and_no_fractional_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    none = np.zeros(0)
    monkeypatch.setattr(
        ladder, "solve_lp", lambda o, b, t: LpBound(0.0, 0, False, none, none, False)
    )
    options = random_options(8, 3, 1)
    found = ladder.solve_ladder(
        options, budget_for(options, 8, 25), SolveSettings(30.0, 0.0, 0)
    )
    assert math.isnan(found.lp_bound)
    assert found.step != "fix_and_solve"
    assert plan_feasible(options, found.plan, budget_for(options, 8, 25))


def test_a_zero_limit_stage_returns_its_start_and_an_open_bound() -> None:
    options = options_of([(0, 0, 1, 1.0, 1.0)])
    start = np.array([0])
    stage = ladder.run_milp(options, np.array([5.0]), start, EXACT, 0.0)
    assert stage.status == "time_limit"
    assert stage.rows.tolist() == [0]
    assert math.isinf(stage.bound)


def test_the_bound_is_never_below_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    def low(
        options: Options,
        money: np.ndarray,
        start: np.ndarray,
        settings: SolveSettings,
        limit: float,
    ) -> ladder.Stage:
        return ladder.Stage("optimal", start, 0.0, 0)

    monkeypatch.setattr(ladder, "run_milp", low)
    options = options_of([(0, 0, 1, 1.0, 4.0)])
    found = ladder.solve_ladder(options, [5.0], EXACT)
    assert found.objective == 4.0
    assert found.dual_bound == 4.0
    assert found.gap == 0.0


def test_the_greedy_rows_stay_even_if_fixing_drops_everything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ladder, "fixing_keep", lambda lp, floor: np.zeros(len(lp.x), dtype=bool)
    )
    options = options_of(TIE_ROWS)
    greedy = greedy_ratio(options, [7.0])
    found = ladder.solve_ladder(options, [7.0], EXACT)
    assert found.options_after_fixing == len(greedy.chosen)
    assert found.objective == greedy.objective
    assert found.status == "optimal"


@pytest.mark.parametrize(
    ("objective", "bound", "expected"),
    [
        (5.0, 5.0, 0.0),
        (4.0, 5.0, 0.25),
        (4.0, math.inf, math.inf),
        (0.0, 5.0, math.inf),
    ],
)
def test_the_gap_formula(objective: float, bound: float, expected: float) -> None:
    assert ladder.relative_gap(objective, bound) == expected


def test_a_time_limit_with_a_closed_gap_is_not_a_heuristic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def closed(
        options: Options,
        money: np.ndarray,
        start: np.ndarray,
        settings: SolveSettings,
        limit: float,
    ) -> ladder.Stage:
        return ladder.Stage("time_limit", start, 0.0, 0)

    monkeypatch.setattr(ladder, "run_milp", closed)
    options = options_of([(0, 0, 1, 1.0, 4.0)])
    found = ladder.solve_ladder(options, [5.0], EXACT)
    assert found.status == "time_limit"
    assert found.dual_bound == found.objective == 4.0
    assert found.gap == 0.0
    assert not found.heuristic


def test_a_time_limit_with_an_open_gap_is_a_heuristic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ladder,
        "run_milp",
        lambda options, money, start, settings, limit: ladder.Stage(
            "time_limit", start, 10.0, 0
        ),
    )
    options = options_of([(0, 0, 1, 3.0, 3.0), (1, 0, 1, 3.0, 3.0)])
    found = ladder.solve_ladder(options, [5.0], EXACT)
    assert found.objective == 3.0
    assert found.dual_bound == pytest.approx(5.0)
    assert found.gap > 0
    assert found.heuristic


def test_the_dual_bound_is_never_negative_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ladder,
        "run_milp",
        lambda options, money, start, settings, limit: ladder.Stage(
            "optimal", start, -0.0, 0
        ),
    )
    options = options_of([(0, 0, 1, 1.0, -2.0)])
    found = ladder.solve_ladder(options, [5.0], EXACT)
    assert found.objective == 0.0
    assert math.copysign(1.0, found.dual_bound) == 1.0
    assert math.copysign(1.0, found.lp_bound) == 1.0
