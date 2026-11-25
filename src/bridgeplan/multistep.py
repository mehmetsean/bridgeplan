"""Multi-step check of the probability of poor condition (PoF).

Start: each bridge's last routine inspection in origin - 1 or origin, if not
poor. Outcome: its first routine inspection at least 30 months later, kept
when the rounded years h are 3 to 5. Only bridges with such an inspection are
scored (survivor bias). Cost is O(n) per outcome search step, with n panel
rows, and the search ends at the longest run of inspections after a start.
"""

from dataclasses import dataclass

import numpy as np

from bridgeplan import metrics
from bridgeplan.panel import StartView, pair_work
from bridgeplan.risk import pof
from bridgeplan.types import (
    POOR_MAX,
    BoolArray,
    BridgeTable,
    CohortModel,
    FloatArray,
    IntArray,
    MarkovModel,
    Panel,
)

MIN_MONTHS = 30
MIN_YEARS = 3
MAX_YEARS = 5
TOP = 0.1
ROW_LABELS = ("no_work", "all")


@dataclass(frozen=True)
class MultiRow:
    label: str
    n: int
    n_poor: int
    mean_pof: float | None
    poor_rate: float | None
    brier: float | None
    calibration_in_the_large: float | None
    auc: float | None
    capture_pof: float | None
    capture_rating: float | None


@dataclass(frozen=True)
class MultiResult:
    origin: int
    n_starts: int
    n_no_outcome: int
    rows: tuple[MultiRow, ...]


def start_rows(panel: Panel, origin: int, view: StartView | None = None) -> IntArray:
    """Usable starts."""
    year = panel.year.astype(np.int64)
    first = panel if view is None else view.begin
    known = year <= origin
    if view is not None:
        known &= view.usable
    seen = np.flatnonzero(known)
    bridge = panel.bridge[seen]
    last = np.ones(len(seen), dtype=np.bool_)
    last[:-1] = bridge[1:] != bridge[:-1]
    rows = seen[last]
    ok = (year[rows] >= origin - 1) & (first.rating[rows] > POOR_MAX)
    out: IntArray = rows[ok]
    return out


def outcome_rows(panel: Panel, start: IntArray) -> tuple[IntArray, IntArray]:
    """First later row at least MIN_MONTHS after each start, or -1."""
    months = panel.months()
    n = len(panel)
    found = np.full(len(start), -1, dtype=np.int64)
    gap = np.zeros(len(start), dtype=np.int64)
    active = np.ones(len(start), dtype=np.bool_)
    cur = start + 1
    while active.any():
        safe = np.minimum(cur, n - 1)
        active &= (cur < n) & (panel.bridge[safe] == panel.bridge[start])
        diff = months[safe] - months[start]
        hit = active & (diff >= MIN_MONTHS)
        found[hit] = cur[hit]
        gap[hit] = diff[hit]
        active &= ~hit
        cur = cur + 1
    return found, gap


def rounded_years(months: IntArray) -> IntArray:
    out: IntArray = (months + 6) // 12
    return out


def work_between(
    panel: Panel, start: IntArray, end: IntArray, begin: Panel | None = None
) -> BoolArray:
    """True when a pair of consecutive rows from start up to end has work."""
    here = np.arange(len(panel) - 1)
    same = panel.bridge[1:] == panel.bridge[:-1]
    flag = same & pair_work(panel, here, here + 1, "main", begin)
    total = np.concatenate([[0], np.cumsum(flag)])
    out: BoolArray = (total[end] - total[start]) > 0
    return out


def bridge_table(panel: Panel, rows: IntArray) -> BridgeTable:
    return BridgeTable(
        rating=panel.rating[rows].astype(np.int64),
        culvert=panel.culvert[rows].astype(np.int64),
        material=panel.material[rows].astype(np.int64),
        year_built=panel.year_built[rows].astype(np.int64),
        year=panel.year[rows].astype(np.int64),
    )


def score_row(label: str, p: FloatArray, poor: BoolArray, rating: IntArray) -> MultiRow:
    n = len(p)
    n_poor = int(poor.sum())
    if n == 0:
        return MultiRow(label, 0, 0, None, None, None, None, None, None, None)
    both = 0 < n_poor < n
    y = poor.astype(np.float64)
    return MultiRow(
        label=label,
        n=n,
        n_poor=n_poor,
        mean_pof=float(p.mean()),
        poor_rate=float(y.mean()),
        brier=metrics.brier_binary(p, poor),
        calibration_in_the_large=float(p.mean() - y.mean()),
        auc=metrics.auc(p, poor) if both else None,
        capture_pof=metrics.top_share_capture(p, poor, TOP) if n_poor else None,
        capture_rating=(
            metrics.top_share_capture(-rating.astype(np.float64), poor, TOP)
            if n_poor
            else None
        ),
    )


@dataclass(frozen=True)
class Scored:
    """Forecasts and outcomes of the usable starts."""

    n_starts: int
    n_no_outcome: int
    p: FloatArray
    poor: BoolArray
    rating: IntArray
    worked: BoolArray


def scored(
    panel: Panel,
    model: MarkovModel | CohortModel,
    origin: int,
    view: StartView | None = None,
) -> Scored:
    first = panel if view is None else view.begin
    start = start_rows(panel, origin, view)
    out, months = outcome_rows(panel, start)
    h = rounded_years(months)
    keep = (out >= 0) & (h >= MIN_YEARS) & (h <= MAX_YEARS)
    s, o, h = start[keep], out[keep], h[keep]
    steps = pof(model, bridge_table(first, s), MAX_YEARS)
    return Scored(
        n_starts=len(start),
        n_no_outcome=len(start) - len(s),
        p=steps[np.arange(len(s)), h - 1],
        poor=panel.rating[o] <= POOR_MAX,
        rating=first.rating[s].astype(np.int64),
        worked=work_between(panel, s, o, first),
    )


def check_origin(
    panel: Panel,
    model: MarkovModel | CohortModel,
    origin: int,
    view: StartView | None = None,
) -> MultiResult:
    found = scored(panel, model, origin, view)
    no_work = ~found.worked
    p, poor, rating = found.p, found.poor, found.rating
    rows = (
        score_row("no_work", p[no_work], poor[no_work], rating[no_work]),
        score_row("all", p, poor, rating),
    )
    return MultiResult(origin, found.n_starts, found.n_no_outcome, rows)
