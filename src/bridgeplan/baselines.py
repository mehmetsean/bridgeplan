from collections.abc import Callable, Sequence

import numpy as np

from bridgeplan.options import (
    REHAB,
    REPLACE,
    Options,
    Plan,
    check_menu,
    fits,
    make_plan,
)
from bridgeplan.types import (
    POOR_MAX,
    BridgeTable,
    CohortModel,
    FloatArray,
    IntArray,
    MarkovModel,
)

REHAB_MAX = 6


def likely_rating(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    start_year: int,
    years: int,
) -> IntArray:
    """Likely rating."""
    wait = start_year - 1 - table.year
    if (wait < 0).any():
        raise ValueError("a bridge was inspected in or after start_year")
    steps = model.propagate(table, years + int(wait.max(initial=0)))
    cols = wait[:, None] + np.arange(years)[None, :]
    at = np.take_along_axis(steps, cols[:, :, None], axis=1)
    out: IntArray = at.argmax(axis=2).astype(np.int64)
    return out


def ratios(options: Options) -> FloatArray:
    out = np.full(len(options), np.inf)
    paid = options.cost > 0
    out[paid] = options.benefit[paid] / options.cost[paid]
    return out


def check_walk(
    options: Options, money: FloatArray, rating: IntArray, area: FloatArray
) -> None:
    if rating.shape != (len(area), len(money)):
        raise ValueError("rating must have shape (bridges, years)")
    if len(options) and options.bridge.max() >= len(area):
        raise ValueError("an option names a bridge beyond the area list")


def menu_best(options: Options, n: int, years: int) -> IntArray:
    """Best rows."""
    out = np.full((years, n), -1, dtype=np.int64)
    rows = np.flatnonzero(options.benefit > 0)
    order = rows[np.lexsort((rows, -ratios(options)[rows]))]
    cell = (options.year[order] - 1) * n + options.bridge[order]
    first = np.unique(cell, return_index=True)[1]
    out.reshape(-1)[cell[first]] = order[first]
    return out


def full_grid(options: Options, n: int, years: int) -> IntArray:
    """Row grid."""
    out = np.full((2, years, n), -1, dtype=np.int64)
    if len(options) and (options.action.min() < 0 or options.action.max() > 1):
        raise ValueError("actions must be 0 or 1")
    out[options.action, options.year - 1, options.bridge] = np.arange(len(options))
    if (out < 0).any() or (out >= 0).sum() != len(options):
        raise ValueError("options must hold every bridge, action and year once")
    return out


def walk(
    options: Options,
    money: FloatArray,
    rating: IntArray,
    area: FloatArray,
    row_for: Callable[[int, int], int],
) -> Plan:
    n = len(area)
    treated = [False] * n
    cost = options.cost.tolist()
    chosen: list[int] = []
    for t in range(len(money)):
        left = float(money[t])
        order = np.lexsort((np.arange(n), -area, rating[:, t]))
        for i in order.tolist():
            if rating[i, t] > REHAB_MAX:
                break
            row = row_for(i, t)
            if treated[i] or row < 0 or not fits(cost[row], left):
                continue
            treated[i] = True
            left = max(left - cost[row], 0.0)
            chosen.append(row)
    return make_plan(options, chosen)


def worst_first(
    options: Options,
    budgets: Sequence[float],
    rating: IntArray,
    area: FloatArray,
) -> Plan:
    """Worst first."""
    money = check_menu(options, budgets)
    check_walk(options, money, rating, area)
    grid = full_grid(options, len(area), len(money))

    def row_for(i: int, t: int) -> int:
        action = REPLACE if rating[i, t] <= POOR_MAX else REHAB
        return int(grid[action, t, i])

    return walk(options, money, rating, area, row_for)


def worst_first_menu(
    options: Options,
    budgets: Sequence[float],
    rating: IntArray,
    area: FloatArray,
) -> Plan:
    """Menu order."""
    money = check_menu(options, budgets)
    check_walk(options, money, rating, area)
    best = menu_best(options, len(area), len(money))
    return walk(options, money, rating, area, lambda i, t: int(best[t, i]))


def greedy_ratio(options: Options, budgets: Sequence[float]) -> Plan:
    """Greedy ratio."""
    money = check_menu(options, budgets)
    rows = np.flatnonzero(options.benefit > 0)
    order = rows[np.lexsort((rows, -ratios(options)[rows]))]
    left = money.tolist()
    cost = options.cost.tolist()
    bridge = options.bridge.tolist()
    year = options.year.tolist()
    treated: set[int] = set()
    chosen: list[int] = []
    for row in order.tolist():
        t = year[row] - 1
        if bridge[row] in treated or not fits(cost[row], left[t]):
            continue
        treated.add(bridge[row])
        left[t] = max(left[t] - cost[row], 0.0)
        chosen.append(row)
    return make_plan(options, chosen)
