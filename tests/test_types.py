import dataclasses

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bridgeplan.types import BridgeKey, Transition, class_of, gap_years


def test_class_of_edges() -> None:
    assert class_of(0) == "poor"
    assert class_of(4) == "poor"
    assert class_of(5) == "fair"
    assert class_of(6) == "fair"
    assert class_of(7) == "good"
    assert class_of(9) == "good"


@pytest.mark.parametrize("rating", [-1, 10])
def test_class_of_rejects_out_of_range(rating: int) -> None:
    with pytest.raises(ValueError):
        class_of(rating)


@pytest.mark.parametrize(
    ("months", "expected"),
    [
        (5, None),
        (6, 1),
        (17, 1),
        (18, 2),
        (29, 2),
        (30, 3),
        (41, 3),
        (42, 4),
        (53, 4),
        (54, None),
        (0, None),
    ],
)
def test_gap_years_table(months: int, expected: int | None) -> None:
    assert gap_years(months) == expected


@given(st.integers(min_value=-100, max_value=500))
def test_gap_years_range(months: int) -> None:
    g = gap_years(months)
    assert g is None or 1 <= g <= 4


def test_transition_is_frozen() -> None:
    t = Transition(BridgeKey("01", "A1"), 7, 6, 2, 2020)
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.gap = 3  # type: ignore[misc]


def test_bridge_key_hashable() -> None:
    assert len({BridgeKey("01", "A1"), BridgeKey("01", "A1")}) == 1


def test_table_of_carries_plan_fields() -> None:
    from markov_helpers import make_tr

    from bridgeplan.types import table_of

    tr = make_tr([5, 6], [5, 6], [1, 1])
    table = table_of(tr)
    assert table.deck_area is not None
    assert table.nhs is not None
    assert table.state is not None
    assert len(table.deck_area) == len(table.nhs) == len(table.state) == 2
