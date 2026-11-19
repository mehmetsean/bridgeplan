from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.risk import (
    MIN_CASES,
    REHAB_FALLBACK,
    REPLACE_FALLBACK,
    action_effects,
)
from bridgeplan.types import Transitions
from markov_helpers import make_tr


def with_flags(
    end: list[int],
    built: list[bool],
    rebuilt: list[bool],
    end_year: list[int] | None = None,
) -> Transitions:
    m = len(end)
    tr = make_tr([5] * m, end, [1] * m)
    years = np.array(end_year if end_year else [2010] * m, dtype=np.int64)
    return replace(
        tr,
        new_built=np.array(built, dtype=np.bool_),
        new_reconstructed=np.array(rebuilt, dtype=np.bool_),
        end_year=years,
    )


def many(
    n_replace: int, n_rehab: int, r_replace: int = 8, r_rehab: int = 6
) -> Transitions:
    end = [r_replace] * n_replace + [r_rehab] * n_rehab + [5]
    built = [True] * n_replace + [False] * (n_rehab + 1)
    rebuilt = [False] * n_replace + [True] * n_rehab + [False]
    return with_flags(end, built, rebuilt)


def test_boundary_499_falls_back_and_500_is_empirical() -> None:
    low = action_effects(many(MIN_CASES - 1, MIN_CASES - 1))
    assert low.replace.fallback and low.rehab.fallback
    assert low.replace.n_cases == MIN_CASES - 1
    assert low.replace.probs[REPLACE_FALLBACK] == 1.0
    assert low.rehab.probs[REHAB_FALLBACK] == 1.0
    high = action_effects(many(MIN_CASES, MIN_CASES))
    assert not high.replace.fallback and not high.rehab.fallback
    assert high.replace.probs[8] == 1.0
    assert high.rehab.probs[6] == 1.0


def test_each_action_falls_back_on_its_own() -> None:
    got = action_effects(many(MIN_CASES, MIN_CASES - 1))
    assert not got.replace.fallback
    assert got.rehab.fallback


def test_empirical_shares_and_counts() -> None:
    end = [9] * 300 + [8] * 200 + [7] * 500
    built = [True] * 500 + [False] * 500
    rebuilt = [False] * 500 + [True] * 500
    got = action_effects(with_flags(end, built, rebuilt))
    assert got.replace.n_cases == 500
    assert got.replace.probs[9] == pytest.approx(0.6)
    assert got.replace.probs[8] == pytest.approx(0.4)
    assert got.rehab.n_cases == 500
    assert got.rehab.probs[7] == 1.0


def test_built_change_wins_over_reconstructed_change() -> None:
    both = with_flags([9] * MIN_CASES, [True] * MIN_CASES, [True] * MIN_CASES)
    got = action_effects(both)
    assert got.replace.n_cases == MIN_CASES
    assert got.rehab.n_cases == 0
    assert got.rehab.fallback


def test_only_training_years() -> None:
    end = [9] * 500 + [3] * 500
    years = [2010] * 500 + [2020] * 500
    tr = with_flags(end, [True] * 1000, [False] * 1000, years)
    got = action_effects(tr, last_year=2015)
    assert got.replace.n_cases == 500
    assert got.replace.probs[9] == 1.0
    assert action_effects(tr).replace.n_cases == 1000


def test_empty_input_falls_back() -> None:
    got = action_effects(with_flags([], [], []))
    assert got.replace.fallback and got.rehab.fallback
    assert got.replace.n_cases == 0


def test_min_cases_can_be_set() -> None:
    got = action_effects(many(3, 3), min_cases=3)
    assert not got.replace.fallback


def test_result_is_frozen() -> None:
    got = action_effects(many(1, 1))
    with pytest.raises(AttributeError):
        got.replace = got.rehab  # type: ignore[misc]


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.integers(0, 9), st.booleans(), st.booleans(), st.integers(2000, 2020)
        ),
        max_size=60,
    ),
    st.integers(1, 30),
    st.integers(2000, 2020),
)
def test_properties(
    rows: list[tuple[int, bool, bool, int]], min_cases: int, last: int
) -> None:
    tr = with_flags(
        [r[0] for r in rows],
        [r[1] for r in rows],
        [r[2] for r in rows],
        [r[3] for r in rows],
    )
    got = action_effects(tr, min_cases=min_cases, last_year=last)
    used = [r for r in rows if r[3] <= last]
    assert got.replace.n_cases == sum(r[1] for r in used)
    assert got.rehab.n_cases == sum(r[2] and not r[1] for r in used)
    for effect, n in (
        (got.replace, got.replace.n_cases),
        (got.rehab, got.rehab.n_cases),
    ):
        assert effect.probs.shape == (10,)
        assert effect.probs.sum() == pytest.approx(1.0)
        assert (effect.probs >= 0).all()
        assert effect.fallback == (n < min_cases)


def test_regression_from_panel_rows() -> None:
    from bridgeplan import panel
    from test_panel import make_pair

    tr = panel.transitions(make_pair({}, {"year_built": "2020"}, "3", "9"))
    got = action_effects(tr, min_cases=1)
    assert got.replace.probs[9] == 1.0
    assert got.rehab.fallback
    tr = panel.transitions(make_pair({}, {"reconstructed": "2020"}, "4", "7"))
    got = action_effects(tr, min_cases=1)
    assert got.rehab.probs[7] == 1.0
    assert got.rehab.n_cases == 1


def test_constants_are_pinned() -> None:
    assert MIN_CASES == 500
    assert REPLACE_FALLBACK == 9
    assert REHAB_FALLBACK == 7


def test_end_rating_out_of_range_is_refused() -> None:
    for bad in (10, -1):
        tr = with_flags([bad], [True], [False])
        with pytest.raises(ValueError, match="end_rating"):
            action_effects(tr, min_cases=1)
