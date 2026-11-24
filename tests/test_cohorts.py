from dataclasses import replace

import numpy as np
import pytest

from bridgeplan.cohorts import fit_cohorts, mean_log_loss, tune_kappa
from bridgeplan.markov import EmControl, fit_chain
from bridgeplan.types import (
    BridgeTable,
    CohortModel,
    CohortSpec,
    MarkovModel,
    Transitions,
    table_of,
)
from markov_helpers import make_cohort_tr, make_tr
from test_risk import down_matrix

SPEC = CohortSpec(min_transitions=5)


def two_cohort_data() -> Transitions:
    a = [(5, 5, 1)] * 30 + [(5, 4, 1)] * 10 + [(5, 4, 2)] * 6 + [(4, 3, 1)] * 5
    b = [(5, 5, 1)] * 10 + [(5, 4, 1)] * 30 + [(6, 5, 2)] * 8 + [(4, 4, 1)] * 4
    rows = a + b
    material = [1] * len(a) + [3] * len(b)
    return make_cohort_tr(
        [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], material
    )


def subset(tr: Transitions, mask: np.ndarray) -> Transitions:
    return make_cohort_tr(
        tr.start_rating[mask].tolist(),
        tr.end_rating[mask].tolist(),
        tr.gap[mask].tolist(),
        tr.material[mask].tolist(),
    )


def test_kappa_zero_gives_the_cohort_estimate() -> None:
    tr = two_cohort_data()
    model = fit_cohorts(tr, SPEC, kappa=0.0)
    for material in (1, 3):
        c = int(SPEC.cohort_of(table_for(tr, material))[0])
        alone = fit_chain(subset(tr, tr.material == material))
        assert np.allclose(model.matrices[c], alone.matrix, atol=1e-9)


def table_for(tr: Transitions, material: int) -> BridgeTable:
    t = table_of(tr)
    rows = tr.material == material
    return replace(
        t,
        rating=t.rating[rows],
        culvert=t.culvert[rows],
        material=t.material[rows],
        year_built=t.year_built[rows],
        year=t.year[rows],
    )


def test_huge_kappa_gives_the_pooled_matrix() -> None:
    tr = two_cohort_data()
    model = fit_cohorts(tr, SPEC, kappa=1e9)
    for c in range(SPEC.n_cohorts):
        assert np.allclose(model.matrices[c], model.pooled.matrix, atol=1e-5)


def test_kappa_in_between_lies_between() -> None:
    tr = two_cohort_data()
    low = fit_cohorts(tr, SPEC, kappa=0.0)
    mid = fit_cohorts(tr, SPEC, kappa=50.0)
    c = int(SPEC.cohort_of(table_for(tr, 1))[0])
    d_low = np.abs(low.matrices[c] - low.pooled.matrix).sum()
    d_mid = np.abs(mid.matrices[c] - mid.pooled.matrix).sum()
    assert d_mid < d_low


def test_matrices_are_valid_chains() -> None:
    model = fit_cohorts(two_cohort_data(), SPEC, kappa=10.0)
    assert model.matrices.shape == (40, 10, 10)
    assert np.allclose(model.matrices.sum(axis=2), 1)
    assert (model.matrices >= 0).all()
    assert (model.matrices[:, 0, 0] == 1).all()
    assert (model.matrices[:, 3, 5:] == 0).all()


def test_report_per_cohort() -> None:
    tr = two_cohort_data()
    model = fit_cohorts(tr, SPEC, kappa=10.0)
    assert len(model.models) == 40
    assert sum(m.n_used for m in model.models) == model.pooled.n_used
    used = [c for c, m in enumerate(model.models) if m.n_used > 0]
    assert len(used) == 2
    assert all(model.models[c].converged for c in used)
    assert all(model.models[c].iterations > 0 for c in used)


def test_empty_cohorts_use_the_pooled_matrix() -> None:
    model = fit_cohorts(two_cohort_data(), SPEC, kappa=0.0)
    empty = [c for c, m in enumerate(model.models) if m.n_used == 0]
    assert len(empty) == 38
    for c in empty:
        assert np.array_equal(model.matrices[c], model.pooled.matrix)
        assert model.models[c].iterations == 0
        assert model.models[c].converged


def test_small_cohort_list_uses_the_threshold() -> None:
    tr = two_cohort_data()
    default = fit_cohorts(tr, CohortSpec(), kappa=10.0)
    assert default.small == tuple(range(40))
    strict = fit_cohorts(tr, CohortSpec(min_transitions=50), kappa=10.0)
    used = [c for c, m in enumerate(strict.models) if m.n_used > 0]
    assert set(used).isdisjoint(strict.small)
    tight = fit_cohorts(tr, CohortSpec(min_transitions=60), kappa=10.0)
    assert set(used) <= set(tight.small)
    loose = fit_cohorts(tr, CohortSpec(min_transitions=1), kappa=10.0)
    assert set(loose.small) == {c for c, m in enumerate(loose.models) if m.n_used == 0}


def test_work_and_leaving_zero_rows_are_dropped() -> None:
    tr = make_cohort_tr([0, 5, 5], [3, 5, 4], [1, 1, 1], [1, 1, 1])
    tr = replace(tr, work=np.array([False, False, True]))
    model = fit_cohorts(tr, SPEC, kappa=1.0)
    assert model.pooled.n_used == 1
    assert model.pooled.n_left_zero == 1
    c = int(SPEC.cohort_of(table_for(tr, 1))[0])
    assert model.models[c].n_used == 1
    assert model.models[c].n_left_zero == 1


def test_negative_kappa_is_refused() -> None:
    with pytest.raises(ValueError, match="kappa"):
        fit_cohorts(two_cohort_data(), SPEC, kappa=-1.0)


def test_cohort_uses_age_at_the_start() -> None:
    old = make_cohort_tr([5] * 20, [4] * 20, [1] * 20, [1] * 20, built=[1900] * 20)
    new = make_cohort_tr([5] * 20, [5] * 20, [1] * 20, [1] * 20, built=[2005] * 20)
    rows = [old, new]
    tr = replace(
        old,
        end_rating=np.concatenate([x.end_rating for x in rows]),
        start_rating=np.concatenate([x.start_rating for x in rows]),
        gap=np.concatenate([x.gap for x in rows]),
        material=np.concatenate([x.material for x in rows]),
        culvert=np.concatenate([x.culvert for x in rows]),
        year_built=np.concatenate([x.year_built for x in rows]),
        start_year=np.concatenate([x.start_year for x in rows]),
        end_year=np.concatenate([x.end_year for x in rows]),
        work=np.concatenate([x.work for x in rows]),
        bridge=np.arange(40),
    )
    model = fit_cohorts(tr, SPEC, kappa=0.0)
    assert model.matrices[3, 5, 4] > 0.9
    assert model.matrices[0, 5, 5] > 0.9


def test_predict_proba_rows_sum_to_one() -> None:
    tr = two_cohort_data()
    model = fit_cohorts(tr, SPEC, kappa=10.0)
    out = model.predict_proba(tr, tr.gap)
    assert out.shape == (len(tr), 10)
    assert np.allclose(out.sum(axis=1), 1)
    assert (out > 0).all()


def test_predict_proba_matches_pooled_when_kappa_is_huge() -> None:
    tr = two_cohort_data()
    model = fit_cohorts(tr, SPEC, kappa=1e9)
    pooled = model.pooled.predict_proba(tr, tr.gap)
    assert np.allclose(model.predict_proba(tr, tr.gap), pooled, atol=1e-4)


def test_model_types() -> None:
    model = fit_cohorts(two_cohort_data(), SPEC, kappa=1.0)
    assert isinstance(model, CohortModel)
    assert isinstance(model.pooled, MarkovModel)
    assert model.kappa == 1.0


def test_tune_kappa_picks_from_grid_and_reports_scores() -> None:
    tr = two_cohort_data()
    result = tune_kappa(tr, tr, SPEC, kappas=(0.0, 10.0, 1000.0))
    assert result.best in (0.0, 10.0, 1000.0)
    assert [k for k, _ in result.scores] == [0.0, 10.0, 1000.0]
    assert min(s for _, s in result.scores) == dict(result.scores)[result.best]


def test_tune_kappa_prefers_pooled_when_cohorts_are_alike() -> None:
    rng = np.random.default_rng(3)
    n = 400
    material = rng.choice([1, 3, 5, 7, 0], size=n)
    start = np.full(n, 5)
    end = np.where(rng.random(n) < 0.2, 4, 5)
    tr = make_cohort_tr(start.tolist(), end.tolist(), [1] * n, material.tolist())
    train = subset_rows(tr, slice(0, 40))
    valid = subset_rows(tr, slice(40, n))
    result = tune_kappa(train, valid, SPEC, kappas=(0.0, 1000.0))
    assert result.best == 1000.0


def subset_rows(tr: Transitions, rows: slice) -> Transitions:
    return replace(
        tr,
        bridge=tr.bridge[rows],
        start_rating=tr.start_rating[rows],
        end_rating=tr.end_rating[rows],
        gap=tr.gap[rows],
        start_year=tr.start_year[rows],
        end_year=tr.end_year[rows],
        culvert=tr.culvert[rows],
        material=tr.material[rows],
        year_built=tr.year_built[rows],
        frequency=tr.frequency[rows],
        work=tr.work[rows],
    )


def stay_rows(n: int) -> Transitions:
    return make_cohort_tr([0] * n, [0] * n, [1] * n, [1] * n)


def test_tune_kappa_ties_go_to_the_smaller_kappa() -> None:
    train = two_cohort_data()
    valid = stay_rows(5)
    first = tune_kappa(train, valid, SPEC, kappas=(0.0, 5.0))
    second = tune_kappa(train, valid, SPEC, kappas=(5.0, 0.0))
    assert first.scores[0][1] == first.scores[1][1]
    assert first.best == 0.0
    assert second.best == 0.0


def two_material_data(seed: int, n: int) -> Transitions:
    rng = np.random.default_rng(seed)
    material = np.array([1, 3] * (n // 2))
    drop = np.where(material == 1, 0.05, 0.5)
    end = np.where(rng.random(n) < drop, 4, 5)
    return make_cohort_tr([5] * n, end.tolist(), [1] * n, material.tolist())


def test_tune_kappa_keeps_cohorts_apart_when_they_differ() -> None:
    train = two_material_data(1, 600)
    valid = two_material_data(2, 600)
    result = tune_kappa(train, valid, SPEC, kappas=(0.0, 5.0, 20.0, 5000.0))
    scores = dict(result.scores)
    assert result.best <= 20.0
    assert scores[0.0] < scores[5000.0]


def test_mean_log_loss_by_hand() -> None:
    p = down_matrix(0.2)
    model = CohortModel(
        spec=SPEC,
        pooled=MarkovModel(p, 0.0, 0.0, 0, True, 0.0, 0, 0, 0),
        matrices=np.stack([p] * 40),
        models=(),
        kappa=0.0,
        small=(),
    )
    valid = make_cohort_tr([9, 9, 9, 9, 0], [9, 8, 9, 9, 3], [1, 1, 1, 5, 1], [1] * 5)
    valid = replace(valid, work=np.array([False, False, True, False, False]))
    want = -(np.log(0.8) + np.log(0.2)) / 2
    assert mean_log_loss(model, valid) == pytest.approx(want, rel=1e-4)


def test_pooled_chain_is_fitted_on_train_only() -> None:
    train = two_cohort_data()
    valid = two_material_data(5, 200)
    big = 1e9
    result = tune_kappa(train, valid, SPEC, kappas=(big,))
    from_train = mean_log_loss(fit_cohorts(train, SPEC, big), valid)
    assert dict(result.scores)[big] == from_train
    both = fit_cohorts(
        replace(
            train,
            bridge=np.arange(len(train) + len(valid)),
            start_rating=np.concatenate([train.start_rating, valid.start_rating]),
            end_rating=np.concatenate([train.end_rating, valid.end_rating]),
            gap=np.concatenate([train.gap, valid.gap]),
            start_year=np.concatenate([train.start_year, valid.start_year]),
            end_year=np.concatenate([train.end_year, valid.end_year]),
            culvert=np.concatenate([train.culvert, valid.culvert]),
            material=np.concatenate([train.material, valid.material]),
            year_built=np.concatenate([train.year_built, valid.year_built]),
            frequency=np.concatenate([train.frequency, valid.frequency]),
            work=np.concatenate([train.work, valid.work]),
        ),
        SPEC,
        big,
    )
    assert mean_log_loss(both, valid) != from_train


def test_cohort_with_exactly_the_threshold_is_not_small() -> None:
    spec = CohortSpec(min_transitions=100)
    exact = make_cohort_tr([5] * 100, [5] * 100, [1] * 100, [1] * 100)
    one_short = make_cohort_tr([5] * 99, [5] * 99, [1] * 99, [1] * 99)
    assert 0 not in fit_cohorts(exact, spec).small
    assert 0 in fit_cohorts(one_short, spec).small


def test_nan_and_infinite_kappa_are_refused() -> None:
    tr = two_cohort_data()
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kappa"):
            fit_cohorts(tr, SPEC, kappa=bad)
        with pytest.raises(ValueError, match="kappa"):
            tune_kappa(tr, tr, SPEC, kappas=(0.0, bad))


def test_tune_kappa_needs_validation_rows() -> None:
    tr = two_cohort_data()
    empty = make_tr([], [], [])
    with pytest.raises(ValueError, match="validation"):
        tune_kappa(tr, empty, SPEC)
    flagged = replace(tr, work=np.ones(len(tr), dtype=np.bool_))
    with pytest.raises(ValueError, match="validation"):
        tune_kappa(tr, flagged, SPEC)


def test_tune_kappa_needs_a_grid() -> None:
    tr = two_cohort_data()
    with pytest.raises(ValueError, match="kappa"):
        tune_kappa(tr, tr, SPEC, kappas=())


def test_control_reaches_pooled_cohort_and_tuning_fits() -> None:
    tr = two_cohort_data()
    fixed = EmControl(tol=None, max_steps=4)
    model = fit_cohorts(tr, SPEC, kappa=5.0, control=fixed)
    assert model.pooled.iterations == 4
    assert {m.iterations for m in model.models if m.n_used} == {4}
    result = tune_kappa(tr, tr, SPEC, kappas=(0.0, 5.0), control=fixed)
    assert result.best in (0.0, 5.0)
