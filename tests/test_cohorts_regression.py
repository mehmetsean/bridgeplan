import numpy as np

from bridgeplan.cohorts import fit_cohorts
from bridgeplan.markov import allowed_cells
from bridgeplan.types import CohortSpec, FloatArray
from markov_helpers import make_cohort_tr

# only 1-year gaps, so the MAP estimate has a closed form


def closed_form(counts: FloatArray, prior: FloatArray, kappa: float) -> FloatArray:
    total = np.where(allowed_cells(), counts + 0.1 + kappa * prior, 0.0)
    out: FloatArray = total / total.sum(axis=1, keepdims=True)
    return out


def test_one_year_cohort_matches_the_closed_form() -> None:
    a = [(7, 7)] * 12 + [(7, 6)] * 3 + [(6, 5)] * 2
    b = [(7, 7)] * 4 + [(7, 6)] * 9 + [(6, 5)] * 5
    rows = a + b
    material = [1] * len(a) + [3] * len(b)
    tr = make_cohort_tr(
        [r[0] for r in rows], [r[1] for r in rows], [1] * len(rows), material
    )
    kappa = 20.0
    model = fit_cohorts(tr, CohortSpec(min_transitions=5), kappa=kappa)
    pooled_counts = np.zeros((10, 10))
    for s, e in rows:
        pooled_counts[s, e] += 1
    pooled = closed_form(pooled_counts, np.zeros((10, 10)), 0.0)
    assert np.allclose(model.pooled.matrix, pooled)
    counts_a = np.zeros((10, 10))
    for s, e in a:
        counts_a[s, e] += 1
    assert np.allclose(
        model.matrices[0], closed_form(counts_a, pooled, kappa), atol=1e-9
    )
    counts_b = np.zeros((10, 10))
    for s, e in b:
        counts_b[s, e] += 1
    assert np.allclose(
        model.matrices[8], closed_form(counts_b, pooled, kappa), atol=1e-9
    )
