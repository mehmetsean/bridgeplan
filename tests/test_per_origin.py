import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bridgeplan import columnar, multistep, panel
from bridgeplan.evaluate import split_origin
from bridgeplan.types import NARROW, Counts, Panel
from multi_helpers import slide_model
from nbi_fixtures import bridge_line
from origin_helpers import Obs, make, obs
from panel_files import write_all

ORIGIN = 2016
NOT_IN_LATEST = re.escape("an inspection in the early panel is not in the latest panel")

# Early files.
EARLY = [
    obs(0, 2010, 8, 2010), obs(0, 2012, 6, 2012),
    obs(1, 2013, 7, 2013),
    obs(2, 2015, 6, 2015),
]  # fmt: skip

# Later correction.
LATEST = [
    obs(0, 2010, 4, 2018), obs(0, 2012, 6, 2012),
    obs(1, 2011, 5, 2018), obs(1, 2013, 7, 2013),
    obs(2, 2015, 6, 2015), obs(2, 2017, 5, 2017),
]  # fmt: skip


def views() -> tuple[Panel, panel.StartView]:
    latest = make(LATEST)
    return latest, panel.start_view(latest, make(EARLY), ORIGIN)


def test_training_row_keeps_the_start_rating_known_at_the_origin() -> None:
    latest, view = views()
    plain = panel.transitions(latest)
    seen = panel.transitions(latest, view=view)
    train = split_origin(seen, ORIGIN).train
    assert len(train) > 0
    first = np.flatnonzero((train.bridge == 0) & (train.end_year == 2012))
    assert train.start_rating[first].tolist() == [8]
    old = np.flatnonzero((plain.bridge == 0) & (plain.end_year == 2012))
    assert plain.start_rating[old].tolist() == [4]


def test_work_flag_does_not_come_from_a_later_correction() -> None:
    latest, view = views()
    plain = panel.transitions(latest)
    seen = panel.transitions(latest, view=view)
    row = (seen.bridge == 0) & (seen.end_year == 2012)
    assert seen.work[row].tolist() == [False]
    assert plain.work[(plain.bridge == 0) & (plain.end_year == 2012)].tolist() == [True]


def test_start_not_in_files_up_to_the_origin_is_dropped_and_counted() -> None:
    latest, view = views()
    seen = panel.transitions(latest, view=view)
    ends = seen.end_year[seen.bridge == 1].tolist()
    assert ends == []
    assert seen.counts.get(2013, "start_unseen") == 1
    assert panel.transitions(latest).counts.get(2013, "start_unseen") == 0


def test_test_row_that_starts_after_the_origin_keeps_its_start() -> None:
    latest, view = views()
    seen = panel.transitions(latest, view=view)
    plain = panel.transitions(latest)
    assert seen.counts.get(2017, "start_unseen") == 0
    assert seen.counts.get(2017, "pairs") == 1
    keep = seen.end_year == 2017
    assert (
        seen.start_rating[keep].tolist()
        == plain.start_rating[plain.end_year == 2017].tolist()
    )


def test_pairs_and_unseen_add_up_to_the_pairs_of_the_latest_panel() -> None:
    latest, view = views()
    seen = panel.transitions(latest, view=view)
    plain = panel.transitions(latest)
    for year in (2012, 2013, 2017):
        got = seen.counts.get(year, "pairs") + seen.counts.get(year, "start_unseen")
        assert got == plain.counts.get(year, "pairs")


def test_same_panel_on_both_sides_changes_nothing() -> None:
    latest = make(LATEST)
    view = panel.start_view(latest, latest, 2030)
    same = panel.transitions(latest, view=view)
    plain = panel.transitions(latest)
    assert len(plain) > 0
    assert same.start_rating.tolist() == plain.start_rating.tolist()
    assert same.work.tolist() == plain.work.tolist()
    assert same.counts == plain.counts


def test_restrict_dates_keeps_rows_dated_up_to_the_year() -> None:
    latest = make(LATEST)
    early = panel.restrict_dates(latest, 2016)
    assert early.bridge.tolist() == [0, 0, 1, 1, 2]
    assert early.year.tolist() == [2010, 2012, 2011, 2013, 2015]
    view = panel.start_view(latest, early, 2016)
    assert view.usable.all()
    assert view.begin.rating.tolist() == latest.rating.tolist()


def test_early_row_missing_from_the_latest_panel_is_an_error() -> None:
    latest = make(LATEST)
    early = make([obs(0, 2009, 7, 2009)])
    with pytest.raises(
        ValueError,
        match=re.escape("an inspection in the early panel is not in the latest panel"),
    ):
        panel.start_view(latest, early, ORIGIN)


def test_multistep_start_uses_the_rating_known_at_the_origin() -> None:
    latest = make(
        [
            obs(0, 2016, 4, 2018), obs(0, 2020, 3, 2020),
            obs(1, 2015, 7, 2015), obs(1, 2016, 6, 2018), obs(1, 2019, 6, 2019),
        ]
    )  # fmt: skip
    early = make([obs(0, 2016, 6, 2016), obs(1, 2015, 7, 2015)])
    view = panel.start_view(latest, early, 2016)
    plain = multistep.start_rows(latest, 2016)
    got = multistep.start_rows(latest, 2016, view)
    assert latest.bridge[plain].tolist() == [1]
    assert latest.bridge[got].tolist() == [0, 1]
    assert latest.year[got].tolist() == [2016, 2015]
    assert view.begin.rating[got].tolist() == [6, 7]
    result = multistep.check_origin(latest, slide_model(0.1), 2016, view)
    assert result.n_starts == 2
    assert result.n_no_outcome == 0


def test_empty_early_panel_leaves_only_later_inspections_usable() -> None:
    latest = make(LATEST)
    view = panel.start_view(latest, panel.restrict_dates(latest, 1990), ORIGIN)
    assert view.begin is latest
    assert view.usable.tolist() == (latest.year > ORIGIN).tolist()


def corrected_files(folder: Path) -> dict[int, Path]:
    return write_all(
        {
            2014: [bridge_line("1", "0613", "8")],
            2015: [bridge_line("1", "0615", "7")],
            2018: [bridge_line("1", "0613", "3"), bridge_line("1", "0618", "6")],
        },
        folder,
    )


@pytest.mark.parametrize("build", [panel.build_panel, columnar.build_panel])
def test_files_with_a_later_correction_do_not_reach_the_training_row(
    tmp_path: Path, build: Callable[..., Panel]
) -> None:
    raw = corrected_files(tmp_path)
    latest = build(raw, 1.0)
    early = build(raw, 1.0, max_file_year=ORIGIN)
    view = panel.start_view(latest, early, ORIGIN)
    seen = panel.transitions(latest, view=view)
    plain = panel.transitions(latest)
    assert len(seen) == 2
    assert seen.start_rating.tolist() == [8, 7]
    assert plain.start_rating.tolist() == [3, 7]
    assert seen.work.tolist() == [False, False]
    assert plain.work.tolist() == [True, False]
    train = split_origin(seen, ORIGIN).train
    assert train.end_year.tolist() == [2015]
    assert train.start_rating.tolist() == [8]


def test_empty_latest_panel_with_early_rows_is_an_error() -> None:
    latest = panel.empty_panel(1.0, None, Counts({}))
    early = make([obs(0, 2010, 8, 2010)])
    with pytest.raises(
        ValueError,
        match=re.escape("an inspection in the early panel is not in the latest panel"),
    ):
        panel.start_view(latest, early, ORIGIN)


def test_outcome_never_lands_on_an_unusable_row_dated_up_to_the_origin() -> None:
    latest = make([obs(0, 2015, 7, 2015), obs(0, 2016, 7, 2018), obs(0, 2019, 4, 2019)])
    view = panel.start_view(latest, make([obs(0, 2015, 7, 2015)]), ORIGIN)
    assert view.usable.tolist() == [True, False, True]
    start = multistep.start_rows(latest, ORIGIN, view)
    assert start.tolist() == [0]
    out, months = multistep.outcome_rows(latest, start)
    assert out.tolist() == [2]
    assert months.tolist() == [48]
    result = multistep.check_origin(latest, slide_model(0.1), ORIGIN, view)
    assert (result.n_starts, result.n_no_outcome) == (1, 0)
    assert (result.rows[1].n, result.rows[1].n_poor) == (1, 1)


def reversed_rows(latest: Panel) -> Panel:
    changes = {name: getattr(latest, name)[::-1] for name in NARROW}
    return replace(latest, **changes)


def test_start_view_needs_the_latest_panel_sorted_by_key() -> None:
    latest = make(LATEST)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "the latest panel must be sorted by bridge and inspection month,"
            " with no repeated bridge and month. Build it with build_panel."
        ),
    ):
        panel.start_view(reversed_rows(latest), make(EARLY), ORIGIN)


def test_start_view_needs_unique_keys_in_the_latest_panel() -> None:
    twice = make([obs(0, 2010, 8, 2010), obs(0, 2010, 7, 2018)])
    with pytest.raises(
        ValueError,
        match=re.escape("the latest panel must be sorted by bridge and inspection"),
    ):
        panel.start_view(twice, make(EARLY), ORIGIN)


def test_sorted_check_runs_when_the_early_panel_is_empty() -> None:
    latest = reversed_rows(make(LATEST))
    with pytest.raises(
        ValueError,
        match=re.escape("the latest panel must be sorted by bridge and inspection"),
    ):
        panel.start_view(latest, panel.restrict_dates(latest, 1990), ORIGIN)


def test_month_span_reaches_the_largest_value_that_fits() -> None:
    top = make([obs(0, 5461, 8, 5461, month=3)])
    assert top.months().tolist() == [65535]
    assert panel.start_view(top, top, ORIGIN).usable.tolist() == [True]


@pytest.mark.parametrize("side", ["latest", "early"])
@pytest.mark.parametrize(
    "bad",
    [obs(0, 5461, 8, 5461, month=4), obs(0, -1, 8, 2000, month=1)],
    ids=["above", "below"],
)
def test_month_outside_sixteen_bits_is_an_error(side: str, bad: Obs) -> None:
    fine = make([obs(0, 2010, 8, 2010)])
    odd = make([bad])
    latest, early = (odd, fine) if side == "latest" else (fine, odd)
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"the {side} panel has an inspection month outside 0 to 65535"
            " (year * 12 + month must fit in 16 bits)."
        ),
    ):
        panel.start_view(latest, early, ORIGIN)
