from collections.abc import Sequence
from itertools import product

import numpy as np

from bridgeplan.options import Options

Row = tuple[int, int, int, float, float]


def options_of(rows: Sequence[Row]) -> Options:
    return Options(
        bridge=np.array([r[0] for r in rows], dtype=np.int64),
        action=np.array([r[1] for r in rows], dtype=np.int64),
        year=np.array([r[2] for r in rows], dtype=np.int64),
        cost=np.array([r[3] for r in rows], dtype=np.float64),
        benefit=np.array([r[4] for r in rows], dtype=np.float64),
    )


def triples(options: Options, chosen: Sequence[int]) -> set[tuple[int, int, int]]:
    return {
        (int(options.bridge[i]), int(options.action[i]), int(options.year[i]))
        for i in chosen
    }


def brute_force(options: Options, budgets: Sequence[float]) -> float:
    """Brute force."""
    rows_of: dict[int, list[int]] = {}
    for i, b in enumerate(options.bridge.tolist()):
        rows_of.setdefault(b, []).append(i)
    best = 0.0
    for picks in product(*[[-1, *rows] for rows in rows_of.values()]):
        spend = [0.0] * len(budgets)
        value = 0.0
        for i in picks:
            if i >= 0:
                spend[int(options.year[i]) - 1] += float(options.cost[i])
                value += float(options.benefit[i])
        if all(s <= m for s, m in zip(spend, budgets, strict=True)):
            best = max(best, value)
    return best


def full_options(cost: np.ndarray, benefit: np.ndarray, n: int, years: int) -> Options:
    """Full grid."""
    action, year, bridge = np.meshgrid(
        np.arange(2), np.arange(1, years + 1), np.arange(n), indexing="ij"
    )
    return Options(
        bridge=bridge.ravel().astype(np.int64),
        action=action.ravel().astype(np.int64),
        year=year.ravel().astype(np.int64),
        cost=cost.ravel().astype(np.float64),
        benefit=benefit.ravel().astype(np.float64),
    )


def random_options(n: int, years: int, seed: int) -> Options:
    rng = np.random.default_rng(seed)
    cost = rng.uniform(1, 10, size=(2, years, n))
    return full_options(cost, cost * rng.uniform(0.5, 1.5, size=cost.shape), n, years)
