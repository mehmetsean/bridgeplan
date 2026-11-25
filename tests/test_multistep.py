import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import multistep
from bridgeplan.risk import pof
from bridgeplan.types import Panel
from multi_helpers import make_panel, rec, slide_model


def test_start_is_the_last_inspection_in_the_two_years_if_not_poor() -> None:
    p = make_panel(
        [
            rec(0, 2014, 6), rec(0, 2015, 6), rec(0, 2016, 6),
            rec(1, 2013, 7),
            rec(2, 2015, 4),
            rec(3, 2015, 8), rec(3, 2018, 8),
            rec(4, 2016, 5), rec(4, 2016, 9, month=11),
        ]
    )  # fmt: skip
    got = multistep.start_rows(p, 2016)
    years = p.year[got].tolist()
    bridges = p.bridge[got].tolist()
    assert bridges == [0, 3, 4]
    assert years == [2016, 2015, 2016]
    assert p.month[got].tolist() == [6, 6, 11]


def test_outcome_is_the_first_inspection_three_or_more_years_later() -> None:
    p = make_panel(
        [
            rec(0, 2016, 7), rec(0, 2017, 7), rec(0, 2019, 6), rec(0, 2021, 3),
            rec(1, 2016, 7), rec(1, 2022, 5),
            rec(2, 2016, 7), rec(2, 2018, 6),
            rec(3, 2016, 7), rec(3, 2019, 6, month=1),
        ]
    )  # fmt: skip
    start = multistep.start_rows(p, 2016)
    out, months = multistep.outcome_rows(p, start)
    got = {
        int(p.bridge[s]): (int(o), int(m))
        for s, o, m in zip(start, out, months, strict=True)
    }
    assert got[0] == (2, 36)
    assert got[1] == (5, 72)
    assert got[2][0] == -1
    assert got[3] == (9, 31)


def test_h_is_rounded_years_and_limited_to_three_to_five() -> None:
    assert multistep.rounded_years(np.array([30, 35, 36, 41, 42, 65, 66])).tolist() == [
        3, 3, 3, 3, 4, 5, 6,
    ]  # fmt: skip


def test_work_between_start_and_outcome_flags_items_and_big_rises() -> None:
    p = make_panel(
        [
            rec(0, 2016, 5), rec(0, 2018, 5, rebuilt=2017),
            rec(0, 2019, 5, rebuilt=2017),
            rec(1, 2016, 5), rec(1, 2017, 7), rec(1, 2019, 7),
            rec(2, 2016, 5), rec(2, 2017, 6), rec(2, 2019, 6),
            rec(3, 2015, 5), rec(3, 2016, 5), rec(3, 2019, 5, built=1990),
        ]
    )  # fmt: skip
    start = multistep.start_rows(p, 2016)
    out, _ = multistep.outcome_rows(p, start)
    work = multistep.work_between(p, start, out)
    by = {int(p.bridge[s]): bool(w) for s, w in zip(start, work, strict=True)}
    assert by == {0: True, 1: True, 2: False, 3: True}


def test_scored_returns_forecasts_and_outcomes() -> None:
    rows = []
    for b in range(4):
        rows += [rec(b, 2016, 6), rec(b, 2019, 4 if b < 1 else 6)]
    rows += [rec(4, 2016, 6)]
    p = make_panel(rows)
    got = multistep.scored(p, slide_model(0.1), 2016)
    assert (got.n_starts, got.n_no_outcome) == (5, 1)
    assert got.poor.tolist() == [True, False, False, False]
    assert got.rating.tolist() == [6, 6, 6, 6]
    assert got.worked.tolist() == [False] * 4
    assert len(got.p) == 4
    assert got.p.tolist() == pytest.approx([0.028] * 4)


def test_check_matches_hand_computation() -> None:
    rows = []
    for b in range(20):
        end_rating = 4 if b < 5 else 6
        rows += [rec(b, 2016, 5 + b % 2), rec(b, 2019, end_rating)]
    p = make_panel(rows)
    model = slide_model(0.1)
    res = multistep.check_origin(p, model, 2016)
    assert (res.origin, res.n_starts, res.n_no_outcome) == (2016, 20, 0)
    allrows = res.rows[1]
    assert allrows.label == "all"
    assert allrows.n == 20
    assert allrows.n_poor == 5
    start = multistep.start_rows(p, 2016)
    pred = pof(model, multistep.bridge_table(p, start), 5)[:, 2]
    y = (np.arange(20) < 5).astype(float)
    assert allrows.brier == pytest.approx(float(((pred - y) ** 2).mean()))
    assert allrows.calibration_in_the_large == pytest.approx(
        float(pred.mean() - y.mean())
    )
    assert allrows.mean_pof == pytest.approx(float(pred.mean()))
    assert allrows.poor_rate == pytest.approx(0.25)
    assert allrows.auc is not None
    assert 0.0 <= allrows.auc <= 1.0
    assert allrows.capture_pof is not None
    assert allrows.capture_rating is not None
    assert res.rows[0].label == "no_work"
    assert res.rows[0].n == 20


def test_no_outcome_and_long_gaps_are_counted_out() -> None:
    p = make_panel(
        [
            rec(0, 2016, 6), rec(0, 2019, 6),
            rec(1, 2016, 6), rec(1, 2018, 6),
            rec(2, 2016, 6), rec(2, 2023, 6),
        ]
    )  # fmt: skip
    res = multistep.check_origin(p, slide_model(0.1), 2016)
    assert (res.n_starts, res.n_no_outcome) == (3, 2)
    assert res.rows[1].n == 1


def test_all_work_leaves_the_no_work_row_empty() -> None:
    p = make_panel(
        [rec(b, 2016, 6) for b in range(3)]
        + [rec(b, 2019, 6, built=1999) for b in range(3)]
    )
    res = multistep.check_origin(p, slide_model(0.1), 2016)
    empty = res.rows[0]
    assert empty.n == 0
    assert empty.brier is None
    assert empty.auc is None
    assert res.rows[1].n == 3


def test_no_poor_outcome_has_no_auc_or_capture() -> None:
    p = make_panel(
        [rec(b, 2016, 6) for b in range(4)] + [rec(b, 2019, 6) for b in range(4)]
    )
    row = multistep.check_origin(p, slide_model(0.1), 2016).rows[1]
    assert row.n_poor == 0
    assert (row.auc, row.capture_pof, row.capture_rating) == (None, None, None)
    assert row.brier is not None


def test_all_poor_outcomes_have_capture_but_no_auc() -> None:
    p = make_panel(
        [rec(b, 2016, 5) for b in range(4)] + [rec(b, 2019, 3) for b in range(4)]
    )
    row = multistep.check_origin(p, slide_model(0.1), 2016).rows[1]
    assert row.n_poor == 4
    assert row.auc is None
    assert row.capture_pof == pytest.approx(0.25)


@settings(max_examples=40, deadline=None)
@given(
    data=st.lists(
        st.tuples(
            st.integers(0, 6),
            st.integers(2012, 2024),
            st.integers(1, 12),
            st.integers(0, 9),
        ),
        min_size=2,
        max_size=40,
        unique_by=lambda t: (t[0], t[1], t[2]),
    ),
    down=st.floats(0.0, 0.5),
)
def test_rows_are_consistent_for_random_panels(
    data: list[tuple[int, int, int, int]], down: float
) -> None:
    p = make_panel([rec(b, y, r, month=m) for b, y, m, r in data])
    res = multistep.check_origin(p, slide_model(down), 2016)
    no_work, everyone = res.rows
    assert no_work.n <= everyone.n <= res.n_starts
    assert res.n_no_outcome >= res.n_starts - everyone.n
    for row in res.rows:
        if row.n:
            assert row.brier is not None and 0.0 <= row.brier <= 1.0
            assert row.mean_pof is not None and 0.0 <= row.mean_pof <= 1.0
            if row.auc is not None:
                assert 0.0 <= row.auc <= 1.0


def test_start_year_window_is_origin_minus_one_to_origin() -> None:
    p = make_panel(
        [
            rec(0, 2014, 6),
            rec(1, 2015, 6),
            rec(2, 2016, 6),
            rec(3, 2017, 6),
            rec(4, 2015, 6), rec(4, 2017, 6),
            rec(5, 2014, 6), rec(5, 2017, 6),
        ]
    )  # fmt: skip
    got = multistep.start_rows(p, 2016)
    assert sorted(p.bridge[got].tolist()) == [1, 2, 4]
    assert p.year[got][np.argsort(p.bridge[got])].tolist() == [2015, 2016, 2015]


def test_poor_rating_is_not_a_start_and_four_is_the_limit() -> None:
    p = make_panel([rec(0, 2016, 4), rec(1, 2016, 5)])
    assert p.bridge[multistep.start_rows(p, 2016)].tolist() == [1]


def test_outcome_needs_30_months_not_29() -> None:
    p = make_panel(
        [
            rec(0, 2016, 7, month=6), rec(0, 2018, 7, month=11),
            rec(1, 2016, 7, month=6), rec(1, 2018, 7, month=12),
        ]
    )  # fmt: skip
    start = multistep.start_rows(p, 2016)
    out, months = multistep.outcome_rows(p, start)
    assert out.tolist() == [-1, 3]
    assert months.tolist() == [0, 30]


def gap_panel(extra_months: int) -> Panel:
    rows = []
    for b in range(3):
        end = 2016 * 12 + 6 + extra_months
        rows += [rec(b, 2016, 6), rec(b, (end - 1) // 12, 6, month=(end - 1) % 12 + 1)]
    return make_panel(rows)


@pytest.mark.parametrize(
    ("gap", "kept"),
    [(29, 0), (30, 3), (41, 3), (42, 3), (65, 3), (66, 0), (77, 0)],
)
def test_only_three_to_five_rounded_years_are_scored(gap: int, kept: int) -> None:
    res = multistep.check_origin(gap_panel(gap), slide_model(0.1), 2016)
    assert res.rows[1].n == kept
    assert res.n_no_outcome == 3 - kept


@pytest.mark.parametrize(("gap", "h"), [(30, 3), (42, 4), (54, 5), (65, 5)])
def test_pof_uses_the_step_for_the_rounded_years(gap: int, h: int) -> None:
    p = gap_panel(gap)
    model = slide_model(0.1)
    row = multistep.check_origin(p, model, 2016).rows[1]
    start = multistep.start_rows(p, 2016)
    want = pof(model, multistep.bridge_table(p, start), 5)[:, h - 1].mean()
    assert row.mean_pof == pytest.approx(float(want))


def top_panel() -> Panel:
    starts = [5] * 2 + [6] * 2 + [7] * 4 + [8] * 6 + [9] * 6
    rows = []
    for b, r in enumerate(starts):
        end = 3 if b in (0, 2) else 6
        rows += [rec(b, 2016, r), rec(b, 2019, end)]
    return make_panel(rows)


def test_top_share_is_ten_percent_and_rating_ranks_low_first() -> None:
    row = multistep.check_origin(top_panel(), slide_model(0.1), 2016).rows[1]
    assert row.n == 20
    assert row.n_poor == 2
    assert row.capture_pof == pytest.approx(0.5)
    assert row.capture_rating == pytest.approx(0.5)


def test_rating_capture_is_zero_when_the_best_rated_turn_poor() -> None:
    starts = [5] * 2 + [6] * 2 + [7] * 4 + [8] * 6 + [9] * 6
    rows = []
    for b, r in enumerate(starts):
        end = 3 if b in (14, 15) else 6
        rows += [rec(b, 2016, r), rec(b, 2019, end)]
    row = multistep.check_origin(make_panel(rows), slide_model(0.1), 2016).rows[1]
    assert row.capture_rating == pytest.approx(0.0)
