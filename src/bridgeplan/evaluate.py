from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from bridgeplan import metrics
from bridgeplan.cohorts import DEFAULT_KAPPAS, fit_cohorts, tune_kappa
from bridgeplan.markov import (
    Forecaster,
    fit_chain,
    fit_empirical,
    fit_persistence,
)
from bridgeplan.types import (
    MAX_GAP_YEARS,
    BoolArray,
    FloatArray,
    IntArray,
    Transitions,
    gap_years,
)

MIN_MONTHS = 6
MAX_MONTHS = 12 * MAX_GAP_YEARS + 5

ORIGINS = (2016, 2019, 2022)
HORIZON = 3
MODEL_NAMES = ("persistence", "empirical", "pooled", "cohort")


class TimeGuardError(ValueError):
    pass


def take(tr: Transitions, mask: BoolArray) -> Transitions:
    changes: dict[str, Any] = {}
    for f in fields(tr):
        value = getattr(tr, f.name)
        if isinstance(value, np.ndarray):
            changes[f.name] = value[mask]
    return replace(tr, **changes)


@dataclass(frozen=True)
class Split:
    origin: int
    train: Transitions
    inner: Transitions
    valid: Transitions
    test: Transitions


def split_origin(tr: Transitions, origin: int) -> Split:
    year = tr.end_year
    split = Split(
        origin=origin,
        train=take(tr, year <= origin),
        inner=take(tr, year <= origin - 2),
        valid=take(tr, (year >= origin - 1) & (year <= origin)),
        test=take(tr, (year > origin) & (year <= origin + HORIZON)),
    )
    time_guard(split)
    return split


def time_guard(split: Split) -> None:
    o = split.origin
    parts: list[tuple[str, Transitions, Callable[[IntArray], BoolArray]]] = [
        ("train", split.train, lambda y: y > o),
        ("inner fit", split.inner, lambda y: y > o - 2),
        ("tuning", split.valid, lambda y: (y > o) | (y < o - 1)),
        ("test", split.test, lambda y: (y <= o) | (y > o + HORIZON)),
    ]
    for name, rows, bad in parts:
        if bad(rows.end_year).any():
            raise TimeGuardError(f"{name} rows have an outcome outside its window")


def item91_gap(tr: Transitions) -> IntArray:
    """Years from Item 91 months: under 6 is 1, over 53 is 4, 0 or less is 0."""
    out = np.zeros(len(tr), dtype=np.int64)
    for i, months in enumerate(tr.frequency.tolist()):
        if months <= 0:
            continue
        out[i] = gap_years(months) or (1 if months < MIN_MONTHS else MAX_GAP_YEARS)
    return out


def item91_clamped(tr: Transitions) -> BoolArray:
    months = tr.frequency
    out: BoolArray = (months > 0) & ((months < MIN_MONTHS) | (months > MAX_MONTHS))
    return out


@dataclass(frozen=True)
class Scores:
    n: int
    log_loss: float
    rps: float
    brier: float
    mae: float
    accuracy: float
    within_one: float


def score_rows(p: FloatArray, y: IntArray) -> Scores:
    return Scores(
        n=len(y),
        log_loss=metrics.log_loss(p, y),
        rps=metrics.rps(p, y),
        brier=metrics.brier(p, y),
        mae=metrics.mae_expected(p, y),
        accuracy=metrics.accuracy(p, y),
        within_one=metrics.within_one(p, y),
    )


@dataclass(frozen=True)
class ModelScores:
    name: str
    main: Scores
    with_work: Scores
    realized_gap: Scores
    by_rating: dict[int, Scores]
    by_gap: dict[int, Scores]


@dataclass(frozen=True)
class WindowResult:
    origin: int
    first_year: int
    last_year: int
    n_test: int
    n_item91_dropped: int
    n_item91_clamped: int
    n_gap_differs: int
    n_work: int
    work_share: float
    kappa: float
    models: tuple[ModelScores, ...]


def fit_models(
    split: Split, kappas: Sequence[float]
) -> tuple[float, dict[str, Forecaster]]:
    tuned = tune_kappa(split.inner, split.valid, kappas=kappas)
    pooled = fit_chain(split.train)
    cohort = fit_cohorts(split.train, kappa=tuned.best, pooled=pooled)
    models: dict[str, Forecaster] = {
        "persistence": fit_persistence(split.train),
        "empirical": fit_empirical(split.train),
        "pooled": pooled,
        "cohort": cohort,
    }
    return tuned.best, models


def score_model(
    name: str, model: Forecaster, test: Transitions, gap: IntArray, rows: BoolArray
) -> ModelScores:
    p = model.predict_proba(test, gap)
    p_real = model.predict_proba(test, test.gap)
    y = test.end_rating
    main = rows & ~test.work
    by_rating = {}
    by_gap = {}
    for r in np.unique(test.start_rating[main]):
        by_rating[int(r)] = score_rows(
            p[main & (test.start_rating == r)], y[main & (test.start_rating == r)]
        )
    for g in np.unique(gap[main]):
        by_gap[int(g)] = score_rows(p[main & (gap == g)], y[main & (gap == g)])
    return ModelScores(
        name=name,
        main=score_rows(p[main], y[main]),
        with_work=score_rows(p[rows], y[rows]),
        realized_gap=score_rows(p_real[main], y[main]),
        by_rating=by_rating,
        by_gap=by_gap,
    )


def evaluate_origin(
    tr: Transitions, origin: int, kappas: Sequence[float] = DEFAULT_KAPPAS
) -> WindowResult:
    split = split_origin(tr, origin)
    test = split.test
    gap = item91_gap(test)
    rows = gap > 0
    main = rows & ~test.work
    if not main.any():
        raise ValueError(f"no test rows for origin {origin}")
    kappa, models = fit_models(split, kappas)
    scored = tuple(score_model(n, m, test, gap, rows) for n, m in models.items())
    n_work = int((rows & test.work).sum())
    return WindowResult(
        origin=origin,
        first_year=origin + 1,
        last_year=origin + HORIZON,
        n_test=int(rows.sum()),
        n_item91_dropped=int((~rows).sum()),
        n_item91_clamped=int(item91_clamped(test).sum()),
        n_gap_differs=int((rows & (gap != test.gap)).sum()),
        n_work=n_work,
        work_share=n_work / int(rows.sum()),
        kappa=kappa,
        models=scored,
    )


def evaluate_all(
    tr: Transitions,
    origins: Sequence[int] = ORIGINS,
    kappas: Sequence[float] = DEFAULT_KAPPAS,
) -> tuple[WindowResult, ...]:
    return tuple(evaluate_origin(tr, o, kappas) for o in origins)
