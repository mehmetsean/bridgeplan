from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from bridgeplan import measured, plan_run
from bridgeplan.assumptions import Assumptions
from bridgeplan.bootstrap import Interval
from bridgeplan.ladder import LadderResult
from bridgeplan.metrics_plan import PlanMetrics
from bridgeplan.options import REHAB, REPLACE, make_plan
from bridgeplan.outputs import AnalysisResult, MethodRow
from bridgeplan.plan_inputs import load_unit_costs
from bridgeplan.plan_intervals import PlanIntervals
from bridgeplan.risk import ActionEffects
from bridgeplan.types import BridgeKey, BridgeTable, MarkovModel, Panel
from plan_helpers import chain, down_matrix, effects, plan_table, point
from solve_helpers import options_of

COSTS = load_unit_costs()
SMALL = replace(Assumptions(), time_limit=60.0, gap=0.0, tail_years=3)
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def small_parts() -> tuple[
    MarkovModel, BridgeTable, tuple[BridgeKey, ...], ActionEffects
]:
    """Twelve synthetic bridges, a chain that loses one rating step in 3 years."""
    n = 12
    rng = np.random.default_rng(0)
    rating = rng.integers(3, 9, n).tolist()
    area = rng.uniform(100, 900, n).tolist()
    table = plan_table(rating, area, built=[1960 + 3 * i for i in range(n)])
    keys = tuple(BridgeKey("01", f"S{i:03d}") for i in range(n))
    return chain(down_matrix(0.3)), table, keys, effects(point(9), point(7))


def small_result(a: Assumptions = SMALL, level: float = 1.0) -> AnalysisResult:
    model, table, keys, fx = small_parts()
    fixed = (("kappa", "50.0"),)
    return plan_run.analyse(model, table, keys, fx, COSTS, a, level, 2026, fixed)


def with_seconds(result: AnalysisResult, seconds: float) -> AnalysisResult:
    return replace(
        result, milp=replace(result.milp, seconds=seconds, lp_seconds=seconds / 2)
    )


def hand_result(status: str = "optimal", structure: str = "=cmd") -> AnalysisResult:
    """Three options, two chosen, every number written by hand."""
    options = options_of(
        [
            (0, REPLACE, 2, 100.0, 5.0),
            (1, REHAB, 1, 40.5, 2.5),
            (2, REPLACE, 1, 10.0, 1.0),
        ]
    )
    plan = make_plan(options, [0, 1])
    spend = np.zeros(10)
    spend[0], spend[1] = 40.5, 100.0
    share = np.arange(1, 11) / 40
    metrics = PlanMetrics(
        "milp", 7.5, 7.5 / 140.5, spend, 2, share[-1], share.mean(), share
    )
    box = Interval(7.5, 6.0, 9.0)
    row = MethodRow(metrics, PlanIntervals(box, Interval(0.05, 0.04, 0.06)))
    return AnalysisResult(
        assumptions=SMALL,
        fixed=(("kappa", "50.0"),),
        start_year=2026,
        budget_level=1.0,
        yearly_budget=100.0,
        keys=(
            BridgeKey("01", "A1"),
            BridgeKey("02", structure),
            BridgeKey("03", "C3"),
        ),
        rows=(row,),
        options=options,
        milp=LadderResult(
            status,
            True,
            plan,
            7.5,
            0.0,
            3,
            0.25,
            4,
            3,
            3,
            0.05,
            7.5,
            1,
            "milp_optimal",
            False,
        ),
    )


def tiny_panel(bridges: int = 150) -> Panel:
    """The first bridges of the examples panel (real public NBI sample)."""
    data = measured.read_examples(EXAMPLES)
    keep = data.bridge < bridges
    values = {}
    for f in fields(data):
        column = getattr(data, f.name)
        if f.name in ("key_state", "key_structure"):
            values[f.name] = column[:bridges]
        elif isinstance(column, np.ndarray):
            values[f.name] = column[keep]
    return replace(data, **values)
