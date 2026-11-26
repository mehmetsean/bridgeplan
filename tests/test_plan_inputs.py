import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.plan_inputs import (
    COSTS_FILE,
    HEADER,
    SQFT_PER_SQM,
    UnitCosts,
    deck_area,
    has_cost,
    latest_table,
    load_unit_costs,
    replace_cost,
    sqft_of,
    unit_cost,
)
from bridgeplan.types import STATE_TYPE, IntArray, TextArray
from multi_helpers import make_panel, rec


def ints(*values: int) -> IntArray:
    return np.array(values, dtype=np.int64)


def test_deck_area_bridge_is_length_times_width_in_meters() -> None:
    area = deck_area(ints(355), ints(120), ints(78), ints(0))
    assert area[0] == pytest.approx(426.0)
    assert sqft_of(area)[0] == pytest.approx(4585.4214)


def test_deck_area_culvert_under_fill_uses_approach_width() -> None:
    area = deck_area(ints(355), ints(0), ints(78), ints(1))
    assert area[0] == pytest.approx(276.9)


def test_deck_area_culvert_with_a_width_ignores_approach() -> None:
    area = deck_area(ints(100), ints(50), ints(78), ints(1))
    assert area[0] == pytest.approx(50.0)


def test_deck_area_bridge_with_zero_width_is_zero() -> None:
    assert deck_area(ints(355), ints(0), ints(78), ints(0))[0] == 0.0


def test_conversion_factor() -> None:
    assert SQFT_PER_SQM == 10.7639


def test_costs_file_hand_values() -> None:
    costs = load_unit_costs()
    assert len(costs.names) == 52
    assert (costs.names["01"], costs.nhs["01"], costs.non_nhs["01"]) == (
        "Alabama",
        246,
        215,
    )
    assert (costs.names["72"], costs.nhs["72"], costs.non_nhs["72"]) == (
        "Puerto Rico",
        229,
        410,
    )
    assert costs.nhs["02"] == 678
    assert costs.non_nhs["02"] == 857
    assert "78" not in costs.names


def test_sidecar_matches_the_csv() -> None:
    side = json.loads(COSTS_FILE.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["csv_sha256"] == hashlib.sha256(COSTS_FILE.read_bytes()).hexdigest()
    assert side["rows"] == len(load_unit_costs().names)
    assert side["source_url"] == "https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm"
    assert re.fullmatch(r"[0-9a-f]{64}", side["page_sha256"])
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", side["retrieved"])


def states(*codes: bytes) -> TextArray:
    return np.array(codes, dtype=STATE_TYPE)


def test_unit_cost_picks_nhs_column_when_item_104_is_one() -> None:
    got = unit_cost(load_unit_costs(), states(b"010", b"010", b"720"), ints(1, 0, 0))
    assert got.tolist() == [246.0, 215.0, 410.0]


@pytest.mark.parametrize("fips", ["60", "66", "69", "78"])
def test_unit_cost_unknown_state_is_an_error(fips: str) -> None:
    code = f"{fips}0".encode()
    with pytest.raises(
        ValueError, match=re.escape(f"no unit cost for state code '{fips}'")
    ):
        unit_cost(load_unit_costs(), states(code), ints(1))


def test_has_cost_is_false_only_for_states_without_a_cost() -> None:
    got = has_cost(load_unit_costs(), states(b"010", b"780", b"720", b"600", b"010"))
    assert got.tolist() == [True, False, True, False, True]


def test_has_cost_empty_input() -> None:
    assert len(has_cost(load_unit_costs(), states())) == 0


def test_unit_cost_empty_input() -> None:
    assert len(unit_cost(load_unit_costs(), states(), ints())) == 0


def test_replace_cost_hand_value() -> None:
    area = np.array([100.0])
    got = replace_cost(area, load_unit_costs(), states(b"010"), ints(1))
    assert got[0] == pytest.approx(264791.94)
    off = replace_cost(area, load_unit_costs(), states(b"010"), ints(0))
    assert off[0] == pytest.approx(231423.85)


def write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "costs.csv"
    path.write_bytes(data)
    return path


HEAD = ",".join(HEADER)


def test_load_rejects_non_utf8(tmp_path: Path) -> None:
    text = (
        "costs.csv: cannot read as csv text ('utf-8' codec can't decode byte 0xff"
        " in position 0: invalid start byte)"
    )
    with pytest.raises(ValueError, match=re.escape(text)):
        load_unit_costs(write(tmp_path, b"\xff"))


def test_load_rejects_a_huge_field(tmp_path: Path) -> None:
    data = (HEAD + "\n01,A" + "x" * 200000 + ",1,1\n").encode()
    text = "costs.csv: cannot read as csv text (field larger than field limit (131072))"
    with pytest.raises(ValueError, match=re.escape(text)):
        load_unit_costs(write(tmp_path, data))


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("", "costs.csv: header must be " + HEAD),
        ("fips,state\n", "costs.csv: header must be " + HEAD),
        (HEAD + "\n", "costs.csv: no data rows"),
        (HEAD + "\n01,A,1\n", "costs.csv line 2: expected 4 cells, got 3"),
        (HEAD + "\n\n", "costs.csv line 2: expected 4 cells, got 0"),
        (HEAD + "\n1,A,1,1\n", "costs.csv line 2: fips must be two digits, got '1'"),
        (HEAD + "\nxy,A,1,1\n", "costs.csv line 2: fips must be two digits, got 'xy'"),
        (
            HEAD + "\n01,A,1,1\n01,B,1,1\n",
            "costs.csv line 3: duplicate fips 01",
        ),
        (
            HEAD + "\n01,A,0,1\n",
            "costs.csv line 2: cost must be a positive whole number, got '0'",
        ),
        (
            HEAD + "\n01,A,1,-3\n",
            "costs.csv line 2: cost must be a positive whole number, got '-3'",
        ),
        (
            HEAD + "\n01,A,1,\n",
            "costs.csv line 2: cost must be a positive whole number, got ''",
        ),
    ],
)
def test_load_rejects_bad_files(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        load_unit_costs(write(tmp_path, body.encode()))


@given(
    st.dictionaries(
        st.integers(0, 99).map(lambda n: f"{n:02d}"),
        st.tuples(st.integers(1, 5000), st.integers(1, 5000)),
        min_size=1,
        max_size=20,
    )
)
@settings(max_examples=40, deadline=None)
def test_load_round_trip(
    tmp_path_factory: pytest.TempPathFactory, table: dict[str, tuple[int, int]]
) -> None:
    lines = [HEAD] + [f"{k},S{k},{a},{b}" for k, (a, b) in table.items()]
    path = write(tmp_path_factory.mktemp("c"), ("\n".join(lines) + "\n").encode())
    got = load_unit_costs(path)
    assert got == UnitCosts(
        {k: f"S{k}" for k in table},
        {k: a for k, (a, _) in table.items()},
        {k: b for k, (_, b) in table.items()},
    )


@given(st.binary(max_size=200))
@settings(max_examples=60, deadline=None)
def test_load_only_raises_value_error(
    tmp_path_factory: pytest.TempPathFactory, data: bytes
) -> None:
    path = write(tmp_path_factory.mktemp("c"), data)
    try:
        load_unit_costs(path)
    except ValueError:
        pass


def test_latest_table_takes_the_last_inspection_before_the_year() -> None:
    pn = make_panel(
        [
            rec(0, 2020, 5),
            rec(0, 2023, 4),
            rec(0, 2026, 9),
            rec(1, 2026, 8),
            rec(2, 2024, 7, month=3),
            rec(2, 2024, 6, month=9),
        ]
    )
    perm = np.array([5, 2, 0, 4, 1, 3])
    names = {
        f: getattr(pn, f)[perm]
        for f in ("bridge", "year", "month", "rating", "year_built", "culvert")
    }
    shuffled = replace(pn, **names)
    got = latest_table(shuffled, 2026)
    assert got.rating.tolist() == [4, 6]
    assert got.year.tolist() == [2023, 2024]
    assert got.state is not None
    assert got.state.tolist() == [b"01", b"01"]
