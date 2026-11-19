"""Cluster bootstrap with Poisson weights on per-cluster sums.

For n rows in C clusters and K value columns, one pass makes the sums, then
each draw is a (C,) weight vector times the (C, K) sums: O(n K + B C K).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from bridgeplan.types import FloatArray, IntArray

DRAWS = 1000
SEED = 2026
LEVEL = 0.95
CHUNK_CELLS = 4_000_000


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float


def cluster_codes(ids: np.ndarray) -> IntArray:
    codes: IntArray = np.unique(ids, return_inverse=True)[1].astype(np.int64)
    return codes.reshape(-1)


def check_input(
    values: Mapping[str, FloatArray], clusters: IntArray, draws: int
) -> int:
    if not values:
        raise ValueError("no values to bootstrap")
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    sizes = {len(v) for v in values.values()}
    if len(sizes) != 1:
        raise ValueError("all value columns must have the same length")
    n = sizes.pop()
    if n == 0:
        raise ValueError("no rows to bootstrap")
    if len(clusters) != n:
        raise ValueError("need one cluster code per row")
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("values must be finite")
    return n


def bootstrap_means(
    values: Mapping[str, FloatArray],
    clusters: IntArray,
    draws: int = DRAWS,
    seed: int = SEED,
    level: float = LEVEL,
) -> dict[str, Interval]:
    """Percentile intervals for the mean of each column.

    clusters holds dense codes 0 to C - 1 (see cluster_codes). A draw gives
    cluster c a weight from Poisson(1); the draw's mean of a column is the
    weighted sum over the weighted row count. Draws where every weight is 0
    are skipped.
    """
    check_input(values, clusters, draws)
    names = list(values)
    n_clusters = int(clusters.max()) + 1
    sums = np.stack(
        [np.bincount(clusters, weights=values[k], minlength=n_clusters) for k in names],
        axis=1,
    )
    sizes = np.bincount(clusters, minlength=n_clusters).astype(np.float64)
    rng = np.random.default_rng(seed)
    per_chunk = max(1, CHUNK_CELLS // n_clusters)
    out = np.empty((draws, len(names)))
    done = 0
    while done < draws:
        take = min(per_chunk, draws - done)
        w = rng.poisson(1.0, size=(take, n_clusters)).astype(np.float64)
        den = w @ sizes
        with np.errstate(invalid="ignore", divide="ignore"):
            out[done : done + take] = (w @ sums) / den[:, None]
        done += take
    ok = np.isfinite(out).all(axis=1)
    if not ok.any():
        raise ValueError("no draw had a positive weight. Use more clusters.")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(out[ok], [tail, 100 - tail], axis=0)
    return {
        k: Interval(float(np.mean(values[k])), float(low[i]), float(high[i]))
        for i, k in enumerate(names)
    }
