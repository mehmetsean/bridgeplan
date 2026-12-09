from dataclasses import dataclass
from typing import Protocol

import numpy as np

from bridgeplan.types import (
    MAX_GAP_YEARS,
    N_STATES,
    BoolArray,
    FloatArray,
    IntArray,
    MarkovModel,
    Transitions,
    check_ratings,
    floor_rows,
)

TOL = 1e-10
MAX_STEPS = 5000


@dataclass(frozen=True)
class EmControl:
    """tol None means no stopping rule: run exactly max_steps steps."""

    tol: float | None = TOL
    max_steps: int = MAX_STEPS


DEFAULT_EM = EmControl()
FIXED_500 = EmControl(tol=None, max_steps=500)


class Forecaster(Protocol):
    def predict_proba(self, tr: Transitions, gap: IntArray) -> FloatArray: ...


def fit_rows(tr: Transitions) -> BoolArray:
    keep: BoolArray = (~tr.work) & (tr.gap >= 1) & (tr.gap <= MAX_GAP_YEARS)
    return keep


def check_alpha(alpha: float) -> None:
    if not alpha > 0:
        raise ValueError(f"alpha must be above 0, got {alpha}")


def count_matrices(tr: Transitions, keep: BoolArray) -> FloatArray:
    check_ratings(tr.start_rating[keep])
    check_ratings(tr.end_rating[keep])
    counts = np.zeros((MAX_GAP_YEARS, N_STATES, N_STATES))
    np.add.at(counts, (tr.gap[keep] - 1, tr.start_rating[keep], tr.end_rating[keep]), 1)
    return counts


@dataclass(frozen=True)
class Persistence:
    change: FloatArray
    down_share: float

    def predict_proba(self, tr: Transitions, gap: IntArray) -> FloatArray:
        check_ratings(tr.start_rating)
        e = self.change[np.clip(gap, 1, MAX_GAP_YEARS) - 1]
        start = tr.start_rating
        down = np.where(
            start == 0, 0.0, np.where(start == N_STATES - 1, 1.0, self.down_share)
        )
        out = np.zeros((len(gap), N_STATES))
        rows = np.arange(len(gap))
        out[rows, start] = 1 - e
        out[rows, np.maximum(start - 1, 0)] += e * down
        out[rows, np.minimum(start + 1, N_STATES - 1)] += e * (1 - down)
        return floor_rows(out)


def fit_persistence(tr: Transitions) -> Forecaster:
    keep = fit_rows(tr)
    gap = tr.gap[keep]
    diff = tr.end_rating[keep] - tr.start_rating[keep]
    changed = diff != 0
    overall = float(changed.mean()) if len(diff) else 0.0
    change = np.full(MAX_GAP_YEARS, overall)
    for g in range(1, MAX_GAP_YEARS + 1):
        here = gap == g
        if here.any():
            change[g - 1] = changed[here].mean()
    n_down = int((diff < 0).sum())
    n_up = int((diff > 0).sum())
    share = n_down / (n_down + n_up) if n_down + n_up else 0.5
    return Persistence(change, share)


@dataclass(frozen=True)
class Empirical:
    probs: FloatArray

    def predict_proba(self, tr: Transitions, gap: IntArray) -> FloatArray:
        check_ratings(tr.start_rating)
        out: FloatArray = self.probs[
            np.clip(gap, 1, MAX_GAP_YEARS) - 1, tr.start_rating
        ]
        return floor_rows(out)


def fit_empirical(tr: Transitions, alpha: float = 0.1) -> Forecaster:
    check_alpha(alpha)
    counts = count_matrices(tr, fit_rows(tr)) + alpha
    return Empirical(counts / counts.sum(axis=2, keepdims=True))


def _make_allowed() -> BoolArray:
    i, j = np.indices((N_STATES, N_STATES))
    allowed: BoolArray = j <= i + 1
    allowed[0] = False
    allowed[0, 0] = True
    return allowed


ALLOWED = _make_allowed()
ALLOWED.flags.writeable = False


def allowed_cells() -> BoolArray:
    return ALLOWED.copy()


def powers_of(p: FloatArray) -> list[FloatArray]:
    out = [np.eye(N_STATES)]
    for _ in range(MAX_GAP_YEARS):
        out.append(out[-1] @ p)
    return out


def pseudo(alpha: float, extra: FloatArray | None) -> FloatArray:
    base = np.full((N_STATES, N_STATES), alpha)
    out: FloatArray = base if extra is None else base + extra
    return out


def objective(
    counts: FloatArray,
    p: FloatArray,
    alpha: float,
    extra: FloatArray | None = None,
    powers: list[FloatArray] | None = None,
) -> tuple[float, float]:
    if powers is None:
        powers = powers_of(p)
    loglik = 0.0
    for g in range(1, MAX_GAP_YEARS + 1):
        n = counts[g - 1]
        pg = powers[g]
        ok = (n > 0) & (pg > 0)
        loglik += float((n[ok] * np.log(pg[ok])).sum())
    prior = float((pseudo(alpha, extra)[ALLOWED] * np.log(p[ALLOWED])).sum())
    return loglik, loglik + prior


def em_step(
    counts: FloatArray,
    p: FloatArray,
    alpha: float,
    extra: FloatArray | None = None,
    powers: list[FloatArray] | None = None,
) -> FloatArray:
    check_alpha(alpha)
    if powers is None:
        powers = powers_of(p)
    total = np.zeros((N_STATES, N_STATES))
    for g in range(1, MAX_GAP_YEARS + 1):
        n = counts[g - 1]
        if not n.any():
            continue
        pg = powers[g]
        w = np.divide(n, pg, out=np.zeros_like(n), where=pg > 0)
        inner = np.zeros((N_STATES, N_STATES))
        for r in range(g):
            inner += powers[r].T @ w @ powers[g - 1 - r].T
        total += p * inner
    total = np.where(ALLOWED, total + pseudo(alpha, extra), 0.0)
    result: FloatArray = total / total.sum(axis=1, keepdims=True)
    return result


def em_run(
    counts: FloatArray,
    p0: FloatArray,
    alpha: float = 0.1,
    control: EmControl = DEFAULT_EM,
    extra: FloatArray | None = None,
) -> tuple[FloatArray, list[float], bool]:
    check_alpha(alpha)
    p = p0
    powers = powers_of(p)
    trace = [objective(counts, p, alpha, extra, powers)[1]]
    converged = False
    for _ in range(control.max_steps):
        p = em_step(counts, p, alpha, extra, powers)
        powers = powers_of(p)
        trace.append(objective(counts, p, alpha, extra, powers)[1])
        if control.tol is not None and trace[-1] - trace[-2] <= control.tol * abs(
            trace[-1]
        ):
            converged = True
            break
    return p, trace, converged


def normalize_allowed(x: FloatArray) -> FloatArray:
    y = np.where(ALLOWED, x, 0.0)
    out: FloatArray = y / y.sum(axis=1, keepdims=True)
    return out


def start_points(counts: FloatArray, alpha: float, seed: int) -> list[FloatArray]:
    smooth = normalize_allowed(counts[0] + alpha)
    fallback = np.zeros((N_STATES, N_STATES))
    fallback[np.arange(N_STATES), np.arange(N_STATES)] = 0.95
    fallback[np.arange(1, N_STATES), np.arange(N_STATES - 1)] = 0.05
    fallback[0, 0] = 1.0
    fallback = normalize_allowed(fallback + 1e-6)
    has_one_year = counts[0].sum(axis=1) > 0
    first = np.where(has_one_year[:, None], smooth, fallback)
    uniform = normalize_allowed(np.ones((N_STATES, N_STATES)))
    rng = np.random.default_rng(seed)
    random = normalize_allowed(rng.random((N_STATES, N_STATES)) + 0.01)
    return [first, uniform, random]


def fit_counts(
    counts: FloatArray,
    alpha: float,
    seed: int,
    extra: FloatArray | None = None,
    control: EmControl = DEFAULT_EM,
) -> tuple[FloatArray, float, float, int, bool, float, int]:
    starts = start_points(counts, alpha, seed)
    runs = [em_run(counts, p0, alpha, control, extra) for p0 in starts]
    best = max(runs, key=lambda run: run[1][-1])
    p = best[0]
    diff = max(float(np.abs(a[0] - b[0]).max()) for a in runs for b in runs)
    powers = powers_of(p)
    n_zero = 0
    for g in range(1, MAX_GAP_YEARS + 1):
        n_zero += int(counts[g - 1][powers[g] == 0].sum())
    loglik, obj = objective(counts, p, alpha, extra)
    return p, loglik, obj, len(best[1]) - 1, best[2], diff, n_zero


def fit_chain(
    tr: Transitions,
    alpha: float = 0.1,
    seed: int = 0,
    control: EmControl = DEFAULT_EM,
) -> MarkovModel:
    check_alpha(alpha)
    keep = fit_rows(tr)
    n_left_zero = int((tr.leaves_zero & keep).sum())
    keep = keep & ~tr.leaves_zero
    counts = count_matrices(tr, keep)
    p, loglik, obj, steps, converged, diff, n_zero = fit_counts(
        counts, alpha, seed, control=control
    )
    return MarkovModel(
        matrix=p,
        loglik=loglik,
        objective=obj,
        iterations=steps,
        converged=converged,
        start_diff=diff,
        n_used=int(counts.sum()),
        n_left_zero=n_left_zero,
        n_zero_prob=n_zero,
    )
