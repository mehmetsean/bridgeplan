"""Plan metrics: expected values under the fitted model.

Poor share is poor deck area over total deck area, per plan year. A treated
bridge follows the poor curve after its action from the action year on.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bridgeplan.options import (
    PLAN_YEARS,
    REPLACE,
    Options,
    Plan,
    check_plan,
    plan_spend,
    poor_after,
    verified_total,
)
from bridgeplan.risk import ActionEffects, pof
from bridgeplan.types import BridgeTable, CohortModel, FloatArray, MarkovModel

DO_NOTHING = "do_nothing"


@dataclass(frozen=True)
class MethodPlan:
    """One method and the option rows its plan indexes."""

    name: str
    options: Options
    plan: Plan


@dataclass(frozen=True)
class PlanMetrics:
    """Expected values for one method."""

    method: str
    avoided: float
    per_dollar: float
    spend: FloatArray
    treated: int
    share_year10: float
    share_mean: float
    share: FloatArray


def treated_curves(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    effects: ActionEffects,
    item: MethodPlan,
    base: FloatArray,
    start_year: int,
) -> FloatArray:
    """Poor probability per bridge and plan year under the plan."""
    out = base.copy()
    options, chosen = item.options, item.plan.chosen
    horizon = base.shape[1]
    for action in np.unique(options.action[chosen]):
        effect = effects.replace if action == REPLACE else effects.rehab
        pick = chosen[options.action[chosen] == action]
        for year in np.unique(options.year[pick]):
            rows = pick[options.year[pick] == year]
            after = poor_after(
                model, table, effect, int(action), int(year), start_year, horizon
            )
            bridges = options.bridge[rows]
            out[bridges, year - 1 :] = after[bridges]
    return out


def summarize(
    item: MethodPlan, curves: FloatArray, area: FloatArray, years: int
) -> PlanMetrics:
    share = (curves * area[:, None]).sum(axis=0) / area.sum()
    spend = plan_spend(item.options, item.plan, years)
    total = float(spend.sum())
    avoided = verified_total(item.options, item.plan)
    return PlanMetrics(
        method=item.name,
        avoided=avoided,
        per_dollar=avoided / total if total > 0 else 0.0,
        spend=spend,
        treated=len(np.unique(item.options.bridge[item.plan.chosen])),
        share_year10=float(share[PLAN_YEARS - 1]),
        share_mean=float(share.mean()),
        share=share[:PLAN_YEARS].copy(),
    )


def compare_plans(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    effects: ActionEffects,
    start_year: int,
    tail_years: int,
    items: Sequence[MethodPlan],
) -> list[PlanMetrics]:
    """Do nothing first, then each method in the order given."""
    if table.deck_area is None:
        raise ValueError("table needs deck_area")
    area = table.deck_area
    if tail_years < 0:
        raise ValueError("tail_years must be 0 or more")
    if len(area) == 0 or not 0 < float(area.sum()) < float("inf"):
        raise ValueError("total deck area must be above 0 and finite")
    for item in items:
        check_plan(item.options, item.plan, len(table), PLAN_YEARS)
    base = pof(model, table, PLAN_YEARS + tail_years, start_year)
    none = np.zeros(0, dtype=np.int64)
    empty = MethodPlan(
        DO_NOTHING, Options(none, none, none, np.zeros(0), np.zeros(0)), Plan(none, 0.0)
    )
    out = [summarize(empty, base, area, PLAN_YEARS)]
    for item in items:
        curves = treated_curves(model, table, effects, item, base, start_year)
        out.append(summarize(item, curves, area, PLAN_YEARS))
    return out
