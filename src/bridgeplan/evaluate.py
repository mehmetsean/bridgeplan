from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from bridgeplan import metrics
from bridgeplan.bootstrap import DRAWS, SEED, Interval, bootstrap_means, cluster_codes
from bridgeplan.cohorts import DEFAULT_KAPPAS, fit_cohorts, tune_kappa
from bridgeplan.markov import (
    DEFAULT_EM,
    EmControl,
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
BASELINES = ("persistence", "empirical")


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


Table = dict[str, dict[str, Interval]]


@dataclass(frozen=True)
class WindowIntervals:
    """Bootstrap intervals on the main rows, fitted models held fixed.

    metrics: model, then metric. vs: baseline, model, metric, as the model
    minus the baseline. vs_states is vs with states as the clusters.
    """

    n_bridges: int
    n_states: int
    metrics: Table
    vs: dict[str, Table]
    vs_states: dict[str, Table]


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
    intervals: WindowIntervals | None


Fitted = tuple[float, dict[str, Forecaster]]


def fit_models(
    split: Split, kappas: Sequence[float], control: EmControl = DEFAULT_EM
) -> Fitted:
    tuned = tune_kappa(split.inner, split.valid, kappas=kappas, control=control)
    pooled = fit_chain(split.train, control=control)
    cohort = fit_cohorts(split.train, kappa=tuned.best, pooled=pooled, control=control)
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


def row_table(
    models: dict[str, Forecaster], test: Transitions, gap: IntArray, main: BoolArray
) -> dict[str, dict[str, FloatArray]]:
    y = test.end_rating[main]
    return {
        name: metrics.row_values(m.predict_proba(test, gap)[main], y)
        for name, m in models.items()
    }


def split_key(key: str) -> tuple[str, str]:
    left, metric = key.split("|")
    return left, metric


def paired_columns(
    rows: dict[str, dict[str, FloatArray]],
) -> dict[str, FloatArray]:
    cols = {}
    for base in BASELINES:
        for name in rows:
            if name != base:
                for metric in metrics.ROW_METRICS:
                    diff = rows[name][metric] - rows[base][metric]
                    cols[f"{base}/{name}|{metric}"] = diff
    return cols


def unpack_paired(found: dict[str, Interval]) -> dict[str, Table]:
    out: dict[str, Table] = {b: {} for b in BASELINES}
    for key, interval in found.items():
        pair, metric = split_key(key)
        base, name = pair.split("/")
        out[base].setdefault(name, {})[metric] = interval
    return out


def make_intervals(
    rows: dict[str, dict[str, FloatArray]],
    test: Transitions,
    main: BoolArray,
    draws: int,
    seed: int,
) -> WindowIntervals:
    cols = {
        f"{name}|{metric}": v
        for name, vals in rows.items()
        for metric, v in vals.items()
    }
    bridges = cluster_codes(test.bridge[main])
    found = bootstrap_means(cols, bridges, draws, seed)
    table: Table = {}
    for key, interval in found.items():
        name, metric = split_key(key)
        table.setdefault(name, {})[metric] = interval
    paired = paired_columns(rows)
    by_bridge = bootstrap_means(paired, bridges, draws, seed)
    states = cluster_codes(test.state[main])
    by_state = bootstrap_means(paired, states, draws, seed)
    return WindowIntervals(
        n_bridges=int(bridges.max()) + 1,
        n_states=int(states.max()) + 1,
        metrics=table,
        vs=unpack_paired(by_bridge),
        vs_states=unpack_paired(by_state),
    )


def evaluate_origin(
    tr: Transitions,
    origin: int,
    kappas: Sequence[float] = DEFAULT_KAPPAS,
    control: EmControl = DEFAULT_EM,
    draws: int = DRAWS,
    seed: int = SEED,
    fitted: Fitted | None = None,
) -> WindowResult:
    split = split_origin(tr, origin)
    test = split.test
    gap = item91_gap(test)
    rows = gap > 0
    main = rows & ~test.work
    if not main.any():
        raise ValueError(f"no test rows for origin {origin}")
    kappa, models = fitted or fit_models(split, kappas, control)
    scored = tuple(score_model(n, m, test, gap, rows) for n, m in models.items())
    intervals = None
    if draws > 0:
        table = row_table(models, test, gap, main)
        intervals = make_intervals(table, test, main, draws, seed)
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
        intervals=intervals,
    )


def evaluate_all(
    tr: Transitions,
    origins: Sequence[int] = ORIGINS,
    kappas: Sequence[float] = DEFAULT_KAPPAS,
    control: EmControl = DEFAULT_EM,
    draws: int = DRAWS,
    seed: int = SEED,
) -> tuple[WindowResult, ...]:
    return tuple(evaluate_origin(tr, o, kappas, control, draws, seed) for o in origins)
