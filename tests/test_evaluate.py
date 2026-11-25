import ast
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridgeplan import evaluate, metrics
from bridgeplan.cohorts import KappaResult, fit_cohorts, tune_kappa
from bridgeplan.markov import EmControl, fit_chain, fit_empirical, fit_persistence
from bridgeplan.types import Transitions
from eval_helpers import make_years
from markov_helpers import make_tr

SRC = Path(__file__).resolve().parent.parent / "src" / "bridgeplan"
KAPPAS = (0.0, 50.0)


def rows_with(end_years: list[int]) -> Transitions:
    m = len(end_years)
    return replace(make_tr([5] * m, [5] * m, [1] * m), end_year=np.array(end_years))


def test_take_filters_every_array() -> None:
    tr = make_years(50)
    sub = evaluate.take(tr, tr.end_year > 2015)
    assert len(sub) == int((tr.end_year > 2015).sum())
    assert len(sub.state) == len(sub) == len(sub.deck_area)
    assert sub.rule == tr.rule


def test_split_windows() -> None:
    tr = make_years()
    s = evaluate.split_origin(tr, 2016)
    assert s.train.end_year.max() <= 2016
    assert s.inner.end_year.max() <= 2014
    assert set(s.valid.end_year.tolist()) == {2015, 2016}
    assert set(s.test.end_year.tolist()) == {2017, 2018, 2019}
    assert len(s.train) == int((tr.end_year <= 2016).sum())


@pytest.mark.parametrize(
    ("part", "year", "text"),
    [
        ("train", 2017, "train"),
        ("inner", 2015, "inner fit"),
        ("valid", 2017, "tuning"),
        ("valid", 2014, "tuning"),
        ("test", 2016, "test"),
        ("test", 2020, "test"),
    ],
)
def test_time_guard_raises(part: str, year: int, text: str) -> None:
    good = evaluate.split_origin(make_years(), 2016)
    changes: dict[str, Any] = {part: rows_with([year])}
    bad = replace(good, **changes)
    with pytest.raises(evaluate.TimeGuardError, match=text):
        evaluate.time_guard(bad)


def test_time_guard_passes_on_clean_split() -> None:
    evaluate.time_guard(evaluate.split_origin(make_years(), 2019))


def rewrite_after(tr: Transitions, origin: int, seed: int) -> Transitions:
    rng = np.random.default_rng(seed)
    late = tr.end_year > origin
    end = np.where(late, rng.integers(0, 10, len(tr)), tr.end_rating)
    work = np.where(late, rng.random(len(tr)) < 0.5, tr.work)
    return replace(tr, end_rating=end, work=work)


@pytest.mark.parametrize("origin", [2016, 2019])
def test_rewriting_after_origin_changes_no_training_output(origin: int) -> None:
    tr = make_years()
    other = rewrite_after(tr, origin, 1)
    a = evaluate.split_origin(tr, origin)
    b = evaluate.split_origin(other, origin)
    assert not np.array_equal(a.test.end_rating, b.test.end_rating)
    for x, y in ((a.train, b.train), (a.inner, b.inner), (a.valid, b.valid)):
        assert np.array_equal(x.end_rating, y.end_rating)
    ka, ma = evaluate.fit_models(a, KAPPAS)
    kb, mb = evaluate.fit_models(b, KAPPAS)
    assert ka == kb
    gap = evaluate.item91_gap(a.test)
    for name in evaluate.MODEL_NAMES:
        pa = ma[name].predict_proba(a.test, gap)
        pb = mb[name].predict_proba(b.test, gap)
        assert np.array_equal(pa, pb)


def test_item91_gap_mapping() -> None:
    tr = replace(
        make_tr([5] * 6, [5] * 6, [1] * 6),
        frequency=np.array([0, 5, 6, 24, 53, 54]),
    )
    assert evaluate.item91_gap(tr).tolist() == [0, 1, 1, 2, 4, 4]
    assert evaluate.item91_clamped(tr).tolist() == [
        False,
        True,
        False,
        False,
        False,
        True,
    ]


def test_evaluate_origin_counts_and_shapes() -> None:
    tr = make_years()
    res = evaluate.evaluate_origin(tr, 2016, KAPPAS)
    test = evaluate.split_origin(tr, 2016).test
    assert (res.first_year, res.last_year) == (2017, 2019)
    assert res.n_test + res.n_item91_dropped == len(test)
    assert res.n_item91_dropped == int((test.frequency == 0).sum())
    assert res.n_item91_clamped == 0
    assert res.n_work == int((test.work & (test.frequency > 0)).sum())
    assert res.work_share == pytest.approx(res.n_work / res.n_test)
    assert res.n_gap_differs == 0
    assert res.kappa in KAPPAS
    assert [m.name for m in res.models] == list(evaluate.MODEL_NAMES)
    for m in res.models:
        assert m.main.n == res.n_test - res.n_work
        assert m.with_work.n == res.n_test
        assert sum(s.n for s in m.by_gap.values()) == m.main.n
        assert sum(s.n for s in m.by_rating.values()) == m.main.n


def test_scores_match_direct_model_calls() -> None:
    tr = make_years()
    res = evaluate.evaluate_origin(tr, 2016, KAPPAS)
    s = evaluate.split_origin(tr, 2016)
    kappa, models = evaluate.fit_models(s, KAPPAS)
    assert kappa == tune_kappa(s.inner, s.valid, kappas=KAPPAS).best
    direct = {
        "persistence": fit_persistence(s.train),
        "empirical": fit_empirical(s.train),
        "pooled": fit_chain(s.train),
        "cohort": fit_cohorts(s.train, kappa=kappa),
    }
    gap = evaluate.item91_gap(s.test)
    for name, model in direct.items():
        want = model.predict_proba(s.test, gap)
        assert np.array_equal(models[name].predict_proba(s.test, gap), want), name
    keep = (gap > 0) & ~s.test.work
    p = direct["persistence"].predict_proba(s.test, gap)[keep]
    assert res.models[0].main == evaluate.score_rows(p, s.test.end_rating[keep])


def test_clamped_gaps_are_counted_and_scored() -> None:
    tr = make_years()
    odd = replace(tr, frequency=np.where(tr.frequency > 0, 3, 0))
    res = evaluate.evaluate_origin(odd, 2016, KAPPAS)
    assert res.n_item91_clamped == res.n_test
    assert set(res.models[0].by_gap) == {1}


def test_gap_only_in_work_rows_is_absent_from_by_gap() -> None:
    tr = make_years()
    test_rows = (tr.end_year > 2016) & (tr.end_year <= 2019)
    freq = np.where(tr.frequency > 0, 12, 0)
    freq = np.where(test_rows & (tr.gap == 4), 48, freq)
    work = np.where(test_rows & (tr.gap == 4), True, tr.work & (tr.gap != 4))
    odd = replace(tr, frequency=freq, work=work)
    res = evaluate.evaluate_origin(odd, 2016, KAPPAS)
    assert (test_rows & (freq == 48) & work).any()
    for m in res.models:
        assert 4 not in m.by_gap
        assert 1 in m.by_gap


def test_all_work_flagged_means_no_test_rows() -> None:
    tr = make_years()
    flagged = replace(tr, work=np.ones(len(tr), dtype=np.bool_))
    with pytest.raises(ValueError, match="no test rows"):
        evaluate.evaluate_origin(flagged, 2016, KAPPAS)


def test_split_origin_runs_the_time_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[evaluate.Split] = []
    monkeypatch.setattr(evaluate, "time_guard", seen.append)
    evaluate.split_origin(make_years(), 2016)
    assert len(seen) == 1
    assert seen[0].origin == 2016


def test_realized_gap_row_differs_when_gaps_differ() -> None:
    tr = make_years()
    longer = replace(tr, frequency=np.where(tr.frequency > 0, 24, 0))
    res = evaluate.evaluate_origin(longer, 2016, KAPPAS)
    assert res.n_gap_differs > 0
    pers = res.models[0]
    assert pers.main != pers.realized_gap
    assert set(pers.by_gap) == {2}
    assert pers.by_gap[2].n == pers.main.n
    s = evaluate.split_origin(longer, 2016)
    gap = evaluate.item91_gap(s.test)
    main = (gap > 0) & ~s.test.work
    model = fit_persistence(s.train)
    p = model.predict_proba(s.test, gap)
    p_real = model.predict_proba(s.test, s.test.gap)
    y = s.test.end_rating
    want = evaluate.score_rows(p[main], y[main])
    assert pers.by_gap[2] == want
    assert want != evaluate.score_rows(p_real[main], y[main])
    for r, got in pers.by_rating.items():
        rows = main & (s.test.start_rating == r)
        assert got == evaluate.score_rows(p[rows], y[rows])
        assert got != evaluate.score_rows(p_real[rows], y[rows])


def test_evaluate_all_uses_three_origins() -> None:
    out = evaluate.evaluate_all(make_years(), kappas=KAPPAS)
    assert [w.origin for w in out] == [2016, 2019, 2022]


def test_no_test_rows_is_an_error() -> None:
    tr = make_years(last=2016)
    with pytest.raises(ValueError, match="no test rows"):
        evaluate.evaluate_origin(tr, 2016, KAPPAS)


def imports_of(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
            found.update(f"{node.module}.{a.name}" for a in node.names)
    return found


def test_only_the_reporting_layer_imports_evaluate() -> None:
    for path in SRC.glob("*.py"):
        if path.stem in ("evaluate", "measured", "full_run", "cli"):
            continue
        for imported in imports_of(path):
            assert "evaluate" not in imported.split("."), (path.name, imported)


def test_kappa_is_tuned_on_inner_and_tuning_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = evaluate.split_origin(make_years(), 2016)
    calls: list[tuple[Transitions, Transitions]] = []

    def spy(train: Transitions, valid: Transitions, **kw: Any) -> KappaResult:
        calls.append((train, valid))
        return tune_kappa(train, valid, **kw)

    monkeypatch.setattr(evaluate, "tune_kappa", spy)
    evaluate.fit_models(s, KAPPAS)
    assert calls[0][0] is s.inner
    assert calls[0][1] is s.valid


def window(draws: int = 200) -> evaluate.WindowResult:
    tr = replace(make_years(), state=np.array(["01", "02", "03"] * 1000))
    return evaluate.evaluate_origin(tr, 2016, KAPPAS, draws=draws)


def test_intervals_have_every_model_metric_and_pair() -> None:
    iv = window().intervals
    assert iv is not None
    assert set(iv.metrics) == set(evaluate.MODEL_NAMES)
    for table in iv.metrics.values():
        assert set(table) == set(metrics.ROW_METRICS)
    for base in evaluate.BASELINES:
        assert base not in iv.vs[base]
        assert len(iv.vs[base]) == 3
        assert set(iv.vs_states[base]) == set(iv.vs[base])
    assert iv.n_states == 3
    assert iv.n_bridges > 100


def test_interval_estimates_match_the_scores() -> None:
    res = window()
    iv = res.intervals
    assert iv is not None
    for m in res.models:
        got = iv.metrics[m.name]
        assert got["log_loss"].estimate == pytest.approx(m.main.log_loss)
        assert got["rps"].estimate == pytest.approx(m.main.rps)
        assert got["brier"].estimate == pytest.approx(m.main.brier)
        assert got["mae"].estimate == pytest.approx(m.main.mae)
        assert got["accuracy"].estimate == pytest.approx(m.main.accuracy)
        assert got["within_one"].estimate == pytest.approx(m.main.within_one)
        for lo_hi in got.values():
            assert lo_hi.lower <= lo_hi.upper


def test_paired_estimates_are_score_differences() -> None:
    res = window()
    iv = res.intervals
    assert iv is not None
    by = {m.name: m for m in res.models}
    d = iv.vs["persistence"]["cohort"]["log_loss"]
    assert d.estimate == pytest.approx(
        by["cohort"].main.log_loss - by["persistence"].main.log_loss
    )
    e = iv.vs["empirical"]["pooled"]["rps"]
    assert e.estimate == pytest.approx(by["pooled"].main.rps - by["empirical"].main.rps)
    own = iv.vs_states["empirical"]["persistence"]["brier"]
    assert own.estimate == pytest.approx(
        by["persistence"].main.brier - by["empirical"].main.brier
    )


def test_intervals_are_deterministic_and_seeded() -> None:
    assert window().intervals == window().intervals
    tr = make_years()
    other = evaluate.evaluate_origin(tr, 2016, KAPPAS, draws=200, seed=1)
    same = evaluate.evaluate_origin(tr, 2016, KAPPAS, draws=200)
    assert other.intervals != same.intervals


def test_zero_draws_skips_intervals() -> None:
    assert window(0).intervals is None


def test_prefit_models_are_used() -> None:
    tr = make_years()
    split = evaluate.split_origin(tr, 2016)
    fitted = evaluate.fit_models(split, KAPPAS)
    a = evaluate.evaluate_origin(tr, 2016, KAPPAS, draws=20, fitted=fitted)
    b = evaluate.evaluate_origin(tr, 2016, KAPPAS, draws=20)
    assert a == b


def test_fixed_em_control_reaches_the_fits() -> None:
    tr = make_years()
    fixed = EmControl(tol=None, max_steps=3)
    split = evaluate.split_origin(tr, 2016)
    _, models = evaluate.fit_models(split, KAPPAS, fixed)
    pooled = models["pooled"]
    assert pooled.iterations == 3  # type: ignore[attr-defined]
    out = evaluate.evaluate_all(tr, (2016,), KAPPAS, fixed, draws=10)
    assert len(out) == 1
