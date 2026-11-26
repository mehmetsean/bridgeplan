"""The plan pipeline: fit on the panel, build options, solve, compare."""

from dataclasses import fields

import numpy as np

from bridgeplan import baselines, panel
from bridgeplan.assumptions import Assumptions
from bridgeplan.bootstrap import DRAWS, LEVEL
from bridgeplan.cohorts import fit_cohorts
from bridgeplan.ladder import solve_ladder
from bridgeplan.markov import DEFAULT_EM, EmControl
from bridgeplan.metrics_plan import DO_NOTHING, MethodPlan, compare_plans
from bridgeplan.options import (
    PLAN_YEARS,
    Options,
    Plan,
    base_budget,
    budgets,
    build_options,
    need_plan_fields,
    prune,
)
from bridgeplan.outputs import AnalysisResult, MethodRow
from bridgeplan.plan import SolveSettings
from bridgeplan.plan_inputs import UnitCosts, has_cost, latest_table, replace_cost
from bridgeplan.plan_intervals import plan_intervals
from bridgeplan.risk import ActionEffects, action_effects
from bridgeplan.types import BridgeKey, BridgeTable, CohortModel, MarkovModel, Panel

KAPPA = 50.0


def take(table: BridgeTable, keep: np.ndarray) -> BridgeTable:
    return BridgeTable(**{f.name: getattr(table, f.name)[keep] for f in fields(table)})


def portfolio(
    data: Panel, start_year: int, costs: UnitCosts | None = None
) -> tuple[BridgeTable, tuple[BridgeKey, ...]]:
    """Bridges still in the last file, at their latest inspection.

    With costs, bridges in a state with no unit cost are left out.
    """
    table = latest_table(data, start_year)
    ids = np.unique(data.bridge[data.year < start_year])
    last = np.zeros(data.n_bridges, dtype=np.int64)
    np.maximum.at(last, data.bridge, data.file_year)
    keep = last[ids] == int(data.file_year.max())
    if costs is not None:
        keep &= has_cost(costs, need_plan_fields(table)[2])
    keys = data.keys
    return take(table, keep), tuple(keys[i] for i in ids[keep].tolist())


def fit_models(
    data: Panel, a: Assumptions, control: EmControl = DEFAULT_EM
) -> tuple[CohortModel, ActionEffects]:
    tr = panel.transitions(data, "main")
    model = fit_cohorts(tr, kappa=KAPPA, seed=a.seed, control=control)
    effects = action_effects(
        tr, a.min_cases, None, a.replace_fallback, a.rehab_fallback
    )
    return model, effects


def nothing() -> tuple[Options, Plan]:
    none = np.zeros(0, dtype=np.int64)
    return Options(none, none, none, np.zeros(0), np.zeros(0)), Plan(none, 0.0)


def fixed_settings(control: EmControl) -> tuple[tuple[str, str], ...]:
    steps = "until converged" if control.tol is not None else "fixed"
    return (
        ("kappa", str(KAPPA)),
        ("em_steps", f"{steps}, at most {control.max_steps}"),
        ("bootstrap_draws", str(DRAWS)),
        ("interval_level", str(LEVEL)),
    )


def check_inputs(a: Assumptions, level: float) -> None:
    """Settings and budget level, checked before any slow step."""
    SolveSettings.from_assumptions(a)
    budgets(1.0, level)


def make_menu(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    effects: ActionEffects,
    costs: UnitCosts,
    a: Assumptions,
    start_year: int,
) -> tuple[Options, Options]:
    """All options and the pruned menu."""
    full = build_options(
        model, table, effects, costs, start_year, a.tail_years, a.rehab_ratio
    )
    return full, prune(full)


def yearly_money(table: BridgeTable, costs: UnitCosts, level: float) -> list[float]:
    area, nhs, state = need_plan_fields(table)
    base = base_budget(replace_cost(area, costs, state, nhs), table.rating)
    money = budgets(base, level).tolist()
    if len(set(money)) != 1:
        raise ValueError("budgets must be the same in every year")
    return [float(m) for m in money]


def analyse(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    keys: tuple[BridgeKey, ...],
    effects: ActionEffects,
    costs: UnitCosts,
    a: Assumptions,
    level: float,
    start_year: int,
    fixed: tuple[tuple[str, str], ...] = (),
) -> AnalysisResult:
    area = need_plan_fields(table)[0]
    full, menu = make_menu(model, table, effects, costs, a, start_year)
    money = yearly_money(table, costs, level)
    rating = baselines.likely_rating(model, table, start_year, PLAN_YEARS)
    milp = solve_ladder(menu, money, SolveSettings.from_assumptions(a), len(full))
    methods = [
        MethodPlan(
            "worst_first", full, baselines.worst_first(full, money, rating, area)
        ),
        MethodPlan(
            "worst_first_menu",
            menu,
            baselines.worst_first_menu(menu, money, rating, area),
        ),
        MethodPlan("greedy_ratio", menu, baselines.greedy_ratio(menu, money)),
        MethodPlan("milp", menu, milp.plan),
    ]
    found = compare_plans(model, table, effects, start_year, a.tail_years, methods)
    lookup = {m.name: m for m in methods}
    lookup[DO_NOTHING] = MethodPlan(DO_NOTHING, *nothing())
    rows = tuple(
        MethodRow(
            m,
            plan_intervals(
                lookup[m.method].options,
                lookup[m.method].plan,
                len(table),
                DRAWS,
                a.seed,
            ),
        )
        for m in found
    )
    return AnalysisResult(
        assumptions=a,
        fixed=fixed,
        start_year=start_year,
        budget_level=level,
        yearly_budget=money[0],
        keys=keys,
        rows=rows,
        options=menu,
        milp=milp,
    )


def run_analysis(
    data: Panel,
    a: Assumptions,
    level: float,
    costs: UnitCosts,
    control: EmControl = DEFAULT_EM,
) -> AnalysisResult:
    """Fit on the panel and plan from its last file year."""
    check_inputs(a, level)
    if len(data) == 0:
        raise ValueError("the panel has no inspections")
    start_year = int(data.file_year.max()) + 1
    table, keys = portfolio(data, start_year, costs)
    model, effects = fit_models(data, a, control)
    return analyse(
        model,
        table,
        keys,
        effects,
        costs,
        a,
        level,
        start_year,
        fixed_settings(control),
    )
