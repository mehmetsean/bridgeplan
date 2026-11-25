import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import highspy
import numpy as np

from bridgeplan.assumptions import Assumptions
from bridgeplan.options import Options, Plan, check_menu, make_plan
from bridgeplan.types import FloatArray

MAX_SEED = 2**31 - 1
FRACTION_TOL = 1e-6
STATUS_NAMES = {
    "kOptimal": "optimal",
    "kTimeLimit": "time_limit",
    "kInfeasible": "infeasible",
    "kUnbounded": "unbounded",
    "kUnboundedOrInfeasible": "unbounded_or_infeasible",
    "kIterationLimit": "iteration_limit",
    "kInterrupt": "interrupted",
    "kHighsInterrupt": "interrupted",
    "kSolutionLimit": "solution_limit",
    "kMemoryLimit": "memory_limit",
    "kObjectiveBound": "objective_bound",
    "kObjectiveTarget": "objective_target",
    "kModelEmpty": "model_empty",
    "kModelError": "error",
    "kLoadError": "error",
    "kSolveError": "error",
    "kPresolveError": "error",
    "kPostsolveError": "error",
}
STATUS = {
    getattr(highspy.HighsModelStatus, k): v
    for k, v in STATUS_NAMES.items()
    if hasattr(highspy.HighsModelStatus, k)
}


def status_name(status: highspy.HighsModelStatus) -> str:
    return STATUS.get(status, "stopped")


@dataclass(frozen=True)
class SolveSettings:
    """Solver settings."""

    time_limit: float
    gap: float
    seed: int

    def __post_init__(self) -> None:
        if not 0 < self.time_limit < math.inf:
            raise ValueError("time_limit must be above 0 and finite")
        if not 0 <= self.gap < math.inf:
            raise ValueError("gap must be 0 or more and finite")
        if type(self.seed) is not int or not 0 <= self.seed <= MAX_SEED:
            raise ValueError(f"seed must be a whole number from 0 to {MAX_SEED}")

    @classmethod
    def from_assumptions(cls, a: Assumptions) -> "SolveSettings":
        return cls(a.time_limit, a.gap, a.seed)


@dataclass(frozen=True)
class SolveResult:
    """MILP result."""

    status: str
    found: bool
    plan: Plan
    dual_bound: float
    gap: float
    nodes: int
    seconds: float

    @property
    def objective(self) -> float:
        return self.plan.objective


@dataclass(frozen=True)
class LpBound:
    """LP bound."""

    bound: float
    fractional: int
    basic: bool
    x: FloatArray
    dual: FloatArray = field(default_factory=lambda: np.zeros(0))
    optimal: bool = True


def build_lp(options: Options, money: FloatArray, whole: bool) -> highspy.HighsLp:
    size = len(options)
    bridges, row = np.unique(options.bridge, return_inverse=True)
    n = len(bridges)
    index = np.empty(2 * size, dtype=np.int32)
    index[0::2] = row
    index[1::2] = n + options.year - 1
    value = np.ones(2 * size)
    value[1::2] = options.cost
    lp = highspy.HighsLp()
    lp.num_col_ = size
    lp.num_row_ = n + len(money)
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.col_cost_ = options.benefit
    lp.col_lower_ = np.zeros(size)
    lp.col_upper_ = np.full(size, 1.0 if whole else highspy.kHighsInf)
    lp.row_lower_ = np.full(n + len(money), -highspy.kHighsInf)
    lp.row_upper_ = np.concatenate([np.ones(n), money])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.arange(0, 2 * size + 1, 2, dtype=np.int32)
    lp.a_matrix_.index_ = index
    lp.a_matrix_.value_ = value
    if whole:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * size
    return lp


def new_solver() -> highspy.Highs:
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("threads", 1)
    return solver


def solve_milp(
    options: Options, budgets: Sequence[float], settings: SolveSettings
) -> SolveResult:
    """Solve MILP."""
    money = check_menu(options, budgets)
    if len(options) == 0:
        return SolveResult("optimal", True, make_plan(options, []), 0.0, 0.0, 0, 0.0)
    solver = new_solver()
    solver.setOptionValue("random_seed", settings.seed)
    solver.setOptionValue("time_limit", settings.time_limit)
    solver.setOptionValue("mip_rel_gap", settings.gap)
    solver.passModel(build_lp(options, money, True))
    solver.run()
    info = solver.getInfo()
    found = (
        info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    )
    x = np.array(solver.getSolution().col_value)
    chosen = np.flatnonzero(x > 0.5) if found else np.array([], dtype=np.int64)
    gap = float(info.mip_gap)
    return SolveResult(
        status=status_name(solver.getModelStatus()),
        found=found,
        plan=make_plan(options, chosen),
        dual_bound=float(info.mip_dual_bound),
        gap=gap if math.isfinite(gap) else math.inf,
        nodes=int(info.mip_node_count),
        seconds=float(solver.getRunTime()),
    )


def solve_lp(
    options: Options, budgets: Sequence[float], time_limit: float | None = None
) -> LpBound:
    """LP bound."""
    money = check_menu(options, budgets)
    if len(options) == 0:
        return LpBound(0.0, 0, True, np.zeros(0))
    solver = new_solver()
    solver.setOptionValue("solver", "simplex")
    if time_limit is not None:
        solver.setOptionValue("time_limit", time_limit)
    solver.passModel(build_lp(options, money, False))
    solver.run()
    info = solver.getInfo()
    solution = solver.getSolution()
    x = np.array(solution.col_value)
    split = (x > FRACTION_TOL) & (x < 1 - FRACTION_TOL)
    return LpBound(
        bound=float(info.objective_function_value),
        fractional=len(np.unique(options.bridge[split])),
        basic=solver.getInfo().basis_validity
        == highspy.BasisValidity.kBasisValidityValid,
        x=x,
        dual=np.array(solution.col_dual),
        optimal=solver.getModelStatus() == highspy.HighsModelStatus.kOptimal,
    )
