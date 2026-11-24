import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bridgeplan.markov import (
    DEFAULT_EM,
    EmControl,
    check_alpha,
    count_matrices,
    fit_chain,
    fit_counts,
    fit_rows,
)
from bridgeplan.types import (
    CohortModel,
    CohortSpec,
    MarkovModel,
    Transitions,
    table_of,
)

DEFAULT_KAPPAS = (0.0, 5.0, 20.0, 50.0, 200.0, 1000.0, 5000.0)


@dataclass(frozen=True)
class KappaResult:
    best: float
    scores: tuple[tuple[float, float], ...]


def empty_report(pooled: MarkovModel, n_left_zero: int) -> MarkovModel:
    return MarkovModel(
        matrix=pooled.matrix,
        loglik=0.0,
        objective=0.0,
        iterations=0,
        converged=True,
        start_diff=0.0,
        n_used=0,
        n_left_zero=n_left_zero,
        n_zero_prob=0,
    )


def fit_cohorts(
    tr: Transitions,
    spec: CohortSpec | None = None,
    kappa: float = 0.0,
    alpha: float = 0.1,
    seed: int = 0,
    pooled: MarkovModel | None = None,
    control: EmControl = DEFAULT_EM,
) -> CohortModel:
    check_alpha(alpha)
    if not (math.isfinite(kappa) and kappa >= 0):
        raise ValueError(f"kappa must be finite and 0 or more, got {kappa}")
    spec = spec or CohortSpec()
    pooled = pooled or fit_chain(tr, alpha, seed, control)
    extra = kappa * pooled.matrix
    cohort = spec.cohort_of(table_of(tr))
    keep = fit_rows(tr)
    models = []
    for c in range(spec.n_cohorts):
        mine = keep & (cohort == c)
        n_left_zero = int((tr.leaves_zero & mine).sum())
        counts = count_matrices(tr, mine & ~tr.leaves_zero)
        if counts.sum() == 0:
            models.append(empty_report(pooled, n_left_zero))
            continue
        p, loglik, obj, steps, converged, diff, n_zero = fit_counts(
            counts, alpha, seed, extra, control
        )
        models.append(
            MarkovModel(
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
        )
    small = tuple(c for c, m in enumerate(models) if m.n_used < spec.min_transitions)
    return CohortModel(
        spec=spec,
        pooled=pooled,
        matrices=np.stack([m.matrix for m in models]),
        models=tuple(models),
        kappa=kappa,
        small=small,
    )


def mean_log_loss(model: CohortModel, valid: Transitions) -> float:
    keep = fit_rows(valid) & ~valid.leaves_zero
    probs = model.predict_proba(valid, valid.gap)
    hit = probs[np.arange(len(valid)), valid.end_rating]
    return float(-np.log(hit[keep]).mean())


def tune_kappa(
    train: Transitions,
    valid: Transitions,
    spec: CohortSpec | None = None,
    kappas: Sequence[float] = DEFAULT_KAPPAS,
    alpha: float = 0.1,
    seed: int = 0,
    control: EmControl = DEFAULT_EM,
) -> KappaResult:
    if not kappas:
        raise ValueError("kappa grid is empty")
    if not (fit_rows(valid) & ~valid.leaves_zero).any():
        raise ValueError("no usable validation transitions")
    pooled = fit_chain(train, alpha, seed, control)
    scores = []
    for kappa in kappas:
        model = fit_cohorts(train, spec, kappa, alpha, seed, pooled, control)
        scores.append((float(kappa), mean_log_loss(model, valid)))
    best = min(scores, key=lambda s: (s[1], s[0]))[0]
    return KappaResult(best=best, scores=tuple(scores))
