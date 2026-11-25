import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from bridgeplan.plan_inputs import UnitCosts, replace_cost
from bridgeplan.risk import ActionEffect, ActionEffects, pof
from bridgeplan.safe_text import shown
from bridgeplan.types import (
    POOR_MAX,
    BoolArray,
    BridgeTable,
    CohortModel,
    FloatArray,
    IntArray,
    MarkovModel,
    TextArray,
)

PLAN_YEARS = 10
FEAS_TOL = 1e-9
MAX_MAGNITUDE = 1e15
REPLACE = 0
REHAB = 1


@dataclass(frozen=True)
class Options:
    """Option rows."""

    bridge: IntArray
    action: IntArray
    year: IntArray
    cost: FloatArray
    benefit: FloatArray

    def __len__(self) -> int:
        return len(self.bridge)


def need_plan_fields(table: BridgeTable) -> tuple[FloatArray, IntArray, TextArray]:
    if table.deck_area is None or table.nhs is None or table.state is None:
        raise ValueError("table needs deck_area, nhs and state")
    return table.deck_area, table.nhs, table.state


def poor_after(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    effect: ActionEffect,
    action: int,
    year: int,
    start_year: int,
    horizon: int,
) -> FloatArray:
    """Poor shares."""
    now = start_year + year - 1
    left = horizon - year
    out = np.zeros((len(table), left + 1))
    built = np.full(len(table), now) if action == REPLACE else table.year_built
    for rating in np.flatnonzero(effect.probs):
        if rating <= POOR_MAX:
            out[:, 0] += effect.probs[rating]
        if left == 0:
            continue
        moved = replace(
            table,
            rating=np.full(len(table), rating, dtype=np.int64),
            year=np.full(len(table), now, dtype=np.int64),
            year_built=built,
        )
        steps = model.propagate(moved, left)
        poor = steps[:, :, : POOR_MAX + 1].sum(axis=2)
        out[:, 1:] += effect.probs[rating] * poor
    return out


def build_options(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    effects: ActionEffects,
    costs: UnitCosts,
    start_year: int,
    tail_years: int,
    rehab_ratio: float,
) -> Options:
    """Cost, benefit."""
    if not 0 < rehab_ratio <= 1:
        raise ValueError(
            f"rehab_ratio must be above 0 and at most 1, got {shown(repr(rehab_ratio))}"
        )
    area, nhs, state = need_plan_fields(table)
    horizon = PLAN_YEARS + tail_years
    base = pof(model, table, horizon, start_year)
    full = replace_cost(area, costs, state, nhs)
    parts: list[Options] = []
    n = len(table)
    for action, effect, price in (
        (REPLACE, effects.replace, full),
        (REHAB, effects.rehab, full * rehab_ratio),
    ):
        for year in range(1, PLAN_YEARS + 1):
            after = poor_after(model, table, effect, action, year, start_year, horizon)
            gain = (base[:, year - 1 :] - after).sum(axis=1) * area
            parts.append(
                Options(
                    bridge=np.arange(n, dtype=np.int64),
                    action=np.full(n, action, dtype=np.int64),
                    year=np.full(n, year, dtype=np.int64),
                    cost=price,
                    benefit=gain,
                )
            )
    return join(parts)


def join(parts: list[Options]) -> Options:
    return Options(
        bridge=np.concatenate([p.bridge for p in parts]),
        action=np.concatenate([p.action for p in parts]),
        year=np.concatenate([p.year for p in parts]),
        cost=np.concatenate([p.cost for p in parts]),
        benefit=np.concatenate([p.benefit for p in parts]),
    )


def pick(options: Options, keep: BoolArray | IntArray) -> Options:
    return Options(
        options.bridge[keep],
        options.action[keep],
        options.year[keep],
        options.cost[keep],
        options.benefit[keep],
    )


def prune(options: Options) -> Options:
    """Prune options."""
    useful = pick(options, options.benefit > 0)
    if len(useful) == 0:
        return useful
    group = useful.bridge * (PLAN_YEARS + 1) + useful.year
    order = np.lexsort((-useful.benefit, useful.cost, group))
    sure = pick(useful, order)
    group = group[order]
    _, rank = np.unique(sure.benefit, return_inverse=True)
    top = int(rank.max()) + 1
    _, gid = np.unique(group, return_inverse=True)
    key = gid.astype(np.int64) * (top + 1) + rank + 1
    running = np.maximum.accumulate(key)
    before = np.concatenate([[0], running[:-1]])
    floor = gid.astype(np.int64) * (top + 1)
    before = np.maximum(before, floor)
    return pick(sure, key > before)


def base_budget(replace_cost_each: FloatArray, rating: IntArray) -> float:
    """Yearly dollars."""
    poor = rating <= POOR_MAX
    return float(replace_cost_each[poor].sum()) / PLAN_YEARS


def budgets(base: float, level: float) -> FloatArray:
    if not (0 < level < math.inf):
        raise ValueError(f"level must be above 0 and finite, got {shown(repr(level))}")
    return np.full(PLAN_YEARS, base * level)


@dataclass(frozen=True)
class Plan:
    """Chosen rows."""

    chosen: IntArray
    objective: float


def make_plan(options: Options, chosen: Sequence[int] | IntArray) -> Plan:
    rows = np.sort(np.asarray(chosen, dtype=np.int64))
    return Plan(rows, float(options.benefit[rows].sum()))


def plan_spend(options: Options, plan: Plan, years: int) -> FloatArray:
    out = np.zeros(years)
    np.add.at(out, options.year[plan.chosen] - 1, options.cost[plan.chosen])
    return out


def fits(cost: float, left: float) -> bool:
    """Cost fits left."""
    return cost - left <= FEAS_TOL * max(abs(cost), abs(left))


def plan_feasible(
    options: Options, plan: Plan, budgets_: Sequence[float] | FloatArray
) -> bool:
    """One row per bridge, spend within budgets."""
    bridges = options.bridge[plan.chosen].tolist()
    if len(set(bridges)) != len(bridges):
        return False
    spend = plan_spend(options, plan, len(budgets_))
    return all(fits(float(c), float(m)) for c, m in zip(spend, budgets_, strict=True))


def check_plan(options: Options, plan: Plan, n_bridges: int, years: int) -> None:
    """Valid rows, valid chosen list, one row per bridge."""
    if n_bridges < 0:
        raise ValueError("n_bridges must be 0 or more")
    rows = plan.chosen
    if rows.ndim != 1 or rows.dtype.kind not in "iu":
        raise ValueError("chosen must be a 1-D array of whole numbers")
    if len(rows) and (rows.min() < 0 or rows.max() >= len(options)):
        raise ValueError("chosen rows must be within the options")
    check_menu(options, np.zeros(years))
    bridges = options.bridge[rows]
    if len(rows) and bridges.max() >= n_bridges:
        raise ValueError("a chosen option names a bridge beyond n_bridges")
    if len(np.unique(bridges)) != len(bridges):
        raise ValueError("a plan holds two options for one bridge")


def verified_total(options: Options, plan: Plan) -> float:
    """Benefit of the chosen rows, which must match the plan objective."""
    total = float(options.benefit[plan.chosen].sum())
    if not math.isclose(total, plan.objective, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("plan objective does not match its option rows")
    return total


def check_menu(options: Options, budgets_: Sequence[float] | FloatArray) -> FloatArray:
    """Check inputs."""
    money = np.asarray(budgets_, dtype=np.float64)
    if money.ndim != 1 or len(money) == 0 or not np.isfinite(money).all():
        raise ValueError("budgets must be a non-empty list of finite numbers")
    if (money < 0).any():
        raise ValueError("budgets must be 0 or more")
    if (money > MAX_MAGNITUDE).any():
        raise ValueError(f"budgets must be at most {MAX_MAGNITUDE:g}")
    size = len(options)
    columns = (options.action, options.year, options.cost, options.benefit)
    if any(len(c) != size for c in columns):
        raise ValueError("option arrays must have the same length")
    if size == 0:
        return money
    if options.bridge.min() < 0:
        raise ValueError("bridge numbers must be 0 or more")
    if options.action.min() < 0 or options.action.max() > 1:
        raise ValueError("actions must be 0 or 1")
    if options.year.min() < 1 or options.year.max() > len(money):
        raise ValueError(f"option years must be from 1 to {len(money)}")
    if not (np.isfinite(options.cost).all() and np.isfinite(options.benefit).all()):
        raise ValueError("costs and benefits must be finite")
    if (options.cost < 0).any():
        raise ValueError("costs must be 0 or more")
    if options.cost.max() > MAX_MAGNITUDE:
        raise ValueError(f"costs must be at most {MAX_MAGNITUDE:g}")
    if np.abs(options.benefit).max() > MAX_MAGNITUDE:
        raise ValueError(f"benefits must be within {MAX_MAGNITUDE:g} of 0")
    return money
