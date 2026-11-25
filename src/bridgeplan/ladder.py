"""Size ladder: reduced-cost fixing, greedy start, fix-and-solve."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import highspy
import numpy as np

from bridgeplan.baselines import greedy_ratio
from bridgeplan.options import (
    Options,
    Plan,
    check_menu,
    make_plan,
    pick,
    plan_feasible,
)
from bridgeplan.plan import (
    LpBound,
    SolveResult,
    SolveSettings,
    build_lp,
    new_solver,
    solve_lp,
    status_name,
)
from bridgeplan.types import BoolArray, FloatArray, IntArray

STEP3_SHARE = 0.7
STEP4_SHARE = 0.9
NEAR_TIE = 0.01
BOUND_TOL = 1e-7
INT_TOL = 1e-6


@dataclass(frozen=True)
class LadderResult(SolveResult):
    """Solve result with the ladder facts."""

    options_before: int
    options_after_prune: int
    options_after_fixing: int
    lp_seconds: float
    lp_bound: float
    fractional: int
    step: str
    heuristic: bool


@dataclass(frozen=True)
class Stage:
    status: str
    rows: IntArray
    bound: float
    nodes: int


def fixing_keep(options: Options, lp: LpBound, floor: float) -> BoolArray:
    """Rows that can still beat the floor. Duals are 0 or below for a max LP."""
    cut = floor - BOUND_TOL * (1 + abs(lp.bound))
    keep: BoolArray = lp.bound - np.abs(lp.dual) >= cut
    return keep


def split_bridges(
    options: Options, lp: LpBound, gap: float
) -> tuple[BoolArray, BoolArray]:
    """Rows of bridges the LP leaves integral (fixed), and rows it picked."""
    x = lp.x
    bridge = options.bridge
    size = int(bridge.max()) + 1
    fractional = np.zeros(size, dtype=bool)
    fractional[bridge[(x > INT_TOL) & (x < 1 - INT_TOL)]] = True
    tie = np.zeros(size, dtype=bool)
    loose = (x <= INT_TOL) & (np.abs(lp.dual) <= NEAR_TIE * max(gap, 0.0))
    tie[bridge[loose]] = True
    fixed = ~(fractional | tie)[bridge]
    return fixed, x >= 1 - INT_TOL


def run_milp(
    options: Options,
    money: FloatArray,
    start: IntArray,
    settings: SolveSettings,
    limit: float,
) -> Stage:
    if len(options) == 0:
        return Stage("optimal", start, 0.0, 0)
    if limit <= 0:
        return Stage("time_limit", start, math.inf, 0)
    solver = new_solver()
    solver.setOptionValue("random_seed", settings.seed)
    solver.setOptionValue("time_limit", limit)
    solver.setOptionValue("mip_rel_gap", settings.gap)
    solver.passModel(build_lp(options, money, True))
    first = np.zeros(len(options))
    first[start] = 1.0
    seed = highspy.HighsSolution()
    seed.col_value = first.tolist()
    solver.setSolution(seed)
    solver.run()
    info = solver.getInfo()
    found = (
        info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    )
    x = np.array(solver.getSolution().col_value)
    rows = np.flatnonzero(x > 0.5) if found else start
    bound = float(info.mip_dual_bound)
    return Stage(
        status_name(solver.getModelStatus()),
        rows,
        bound if math.isfinite(bound) else math.inf,
        int(info.mip_node_count),
    )


def fix_and_solve(
    options: Options,
    money: FloatArray,
    lp: LpBound,
    best: Plan,
    settings: SolveSettings,
    limit: float,
) -> tuple[Plan, int]:
    """Step 4: keep the LP choice for integral bridges, solve the rest."""
    gap = lp.bound - best.objective
    fixed, picked = split_bridges(options, lp, gap)
    forced = np.flatnonzero(fixed & picked)
    left = money.copy()
    np.subtract.at(left, options.year[forced] - 1, options.cost[forced])
    free = np.flatnonzero(~fixed)
    rest = pick(options, free)
    stage = run_milp(
        rest, np.maximum(left, 0.0), np.zeros(0, dtype=np.int64), settings, limit
    )
    return make_plan(options, np.concatenate([forced, free[stage.rows]])), stage.nodes


def best_of(
    options: Options, money: FloatArray, greedy: Plan, plans: Sequence[Plan]
) -> Plan:
    ok = [p for p in plans if plan_feasible(options, p, money)] or [greedy]
    return max(ok, key=lambda p: p.objective)


def relative_gap(objective: float, bound: float) -> float:
    if bound <= objective:
        return 0.0
    if objective <= 0 or not math.isfinite(bound):
        return math.inf
    return (bound - objective) / objective


def empty_result(before: int) -> LadderResult:
    none = np.zeros(0, dtype=np.int64)
    return LadderResult(
        "optimal",
        True,
        make_plan(Options(none, none, none, np.zeros(0), np.zeros(0)), []),
        0.0,
        0.0,
        0,
        0.0,
        before,
        0,
        0,
        0.0,
        0.0,
        0,
        "empty",
        False,
    )


def solve_ladder(
    options: Options,
    budgets: Sequence[float],
    settings: SolveSettings,
    options_before: int | None = None,
) -> LadderResult:
    """Solve a pruned menu. The plan rows index the given options."""
    money = check_menu(options, budgets)
    before = len(options) if options_before is None else options_before
    if before < len(options):
        raise ValueError("options_before must be at least the number of options")
    if len(options) == 0:
        return empty_result(before)
    clock = time.perf_counter()
    greedy = greedy_ratio(options, budgets)
    lp = solve_lp(options, budgets, settings.time_limit)
    lp_seconds = time.perf_counter() - clock
    keep = (
        fixing_keep(options, lp, greedy.objective)
        if lp.optimal
        else np.ones(len(options), dtype=bool)
    )
    keep[greedy.chosen] = True
    rows = np.flatnonzero(keep)
    kept = pick(options, rows)
    left = settings.time_limit - (time.perf_counter() - clock)
    start = np.searchsorted(rows, greedy.chosen)
    stage = run_milp(kept, money, start, settings, STEP3_SHARE * left)
    milp_plan = make_plan(options, rows[stage.rows])
    best = best_of(options, money, greedy, [greedy, milp_plan])
    nodes = stage.nodes
    done = stage.status == "optimal"
    step = "milp_optimal"
    if not done:
        step = "incumbent"
        if lp.optimal:
            step = "fix_and_solve"
            left = STEP4_SHARE * (settings.time_limit - (time.perf_counter() - clock))
            local, more = fix_and_solve(
                kept, money, shrink(lp, rows), best, settings, left
            )
            again = make_plan(options, rows[local.chosen])
            best = best_of(options, money, greedy, [best, again])
            nodes += more
    bound = min(stage.bound, lp.bound if lp.optimal else math.inf)
    bound = max(bound, best.objective)
    return LadderResult(
        status=stage.status,
        found=True,
        plan=best,
        dual_bound=bound,
        gap=relative_gap(best.objective, bound),
        nodes=nodes,
        seconds=time.perf_counter() - clock,
        options_before=before,
        options_after_prune=len(options),
        options_after_fixing=len(rows),
        lp_seconds=lp_seconds,
        lp_bound=lp.bound,
        fractional=lp.fractional,
        step=step,
        heuristic=not done,
    )


def shrink(lp: LpBound, rows: IntArray) -> LpBound:
    return LpBound(lp.bound, lp.fractional, lp.basic, lp.x[rows], lp.dual[rows], True)
