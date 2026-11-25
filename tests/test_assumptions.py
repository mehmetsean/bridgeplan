import json
import re
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.assumptions import (
    ASSUMPTIONS_FILE,
    NOTES,
    Assumptions,
    dump_assumptions,
    load_assumptions,
    read_assumptions,
    write_assumptions,
)


def test_committed_file_has_the_spec_values() -> None:
    got = load_assumptions()
    assert got.tail_years == 10
    assert got.rehab_ratio == 0.68
    assert got.plan_sample == 0.05
    assert got.budget_levels == (0.25, 0.5, 1.0, 1.5, 2.0)
    assert got.time_limit == 300.0
    assert got.gap == 1e-4
    assert got.min_cases == 500
    assert (got.replace_fallback, got.rehab_fallback) == (9, 7)


def test_committed_file_is_what_the_writer_makes() -> None:
    assert ASSUMPTIONS_FILE.read_text(encoding="utf-8") == dump_assumptions(
        load_assumptions()
    )


def test_every_assumption_has_a_note() -> None:
    assert set(NOTES) == {f.name for f in fields(Assumptions)}
    body = json.loads(ASSUMPTIONS_FILE.read_text(encoding="utf-8"))["assumptions"]
    assert all(body[k]["note"] == NOTES[k] for k in NOTES)


def test_write_then_load(tmp_path: Path) -> None:
    mine = Assumptions(tail_years=3, budget_levels=(0.5, 2.0), seed=7)
    path = tmp_path / "a.json"
    write_assumptions(mine, path)
    assert load_assumptions(path) == mine


def good() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(dump_assumptions(Assumptions()))
    return data


def text_of(data: Any) -> str:
    return json.dumps(data)


def with_value(name: str, value: Any) -> str:
    data = good()
    data["assumptions"][name]["value"] = value
    return text_of(data)


def test_load_rejects_non_utf8(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_bytes(b"\xff")
    text = (
        "a.json: not utf-8 text ('utf-8' codec can't decode byte 0xff in position 0:"
        " invalid start byte)"
    )
    with pytest.raises(ValueError, match=re.escape(text)):
        load_assumptions(path)


def test_rejects_bad_json() -> None:
    with pytest.raises(ValueError, match=re.escape("assumptions: bad json (Expecting")):
        read_assumptions("{")


def test_rejects_duplicate_keys() -> None:
    text = '{"version": 1, "version": 1}'
    with pytest.raises(
        ValueError, match=re.escape("assumptions: duplicate key 'version'")
    ):
        read_assumptions(text)


def test_rejects_wrong_top_level() -> None:
    message = "assumptions: top level must have version and assumptions"
    for text in (
        "[]",
        "{}",
        '{"version": 1}',
        '{"version": 1, "assumptions": {}, "x": 1}',
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            read_assumptions(text)


def test_rejects_wrong_version() -> None:
    data = good()
    data["version"] = 2
    with pytest.raises(
        ValueError, match=re.escape("assumptions: version must be 1, got 2")
    ):
        read_assumptions(text_of(data))


@pytest.mark.parametrize(
    ("text", "shown"), [("true", "True"), ("1.0", "1.0"), ('"1"', "'1'")]
)
def test_rejects_a_version_that_only_equals_one(text: str, shown: str) -> None:
    body = text_of(good()).replace('"version": 1', f'"version": {text}', 1)
    assert f'"version": {text}' in body
    with pytest.raises(
        ValueError,
        match=re.escape(f"assumptions: version must be 1, got {shown}"),
    ):
        read_assumptions(body)


def test_recursion_error_becomes_a_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def too_deep(*args: object, **kwargs: object) -> object:
        raise RecursionError

    monkeypatch.setattr(json, "loads", too_deep)
    with pytest.raises(
        ValueError, match=re.escape("assumptions: json is nested too deeply")
    ):
        read_assumptions("[]")


@pytest.mark.parametrize("opener", ["[", '{"a":'])
def test_deeply_nested_json_is_a_clean_error(opener: str) -> None:
    with pytest.raises(
        ValueError,
        match="assumptions: (json is nested too deeply|bad json)",
    ):
        read_assumptions(opener * 100_000)


def test_rejects_wrong_keys() -> None:
    names = [f.name for f in fields(Assumptions)]
    message = f"assumptions: keys must be {names}"
    data = good()
    del data["assumptions"]["seed"]
    with pytest.raises(ValueError, match=re.escape(message)):
        read_assumptions(text_of(data))
    data = good()
    data["assumptions"] = []
    with pytest.raises(ValueError, match=re.escape(message)):
        read_assumptions(text_of(data))


def test_rejects_wrong_entry_shape() -> None:
    message = "assumptions: gap must have value and note"
    for entry in (5, {"value": 1}, {"value": 1, "note": "x", "more": 2}):
        data = good()
        data["assumptions"]["gap"] = entry
        with pytest.raises(ValueError, match=re.escape(message)):
            read_assumptions(text_of(data))


def test_rejects_a_note_that_is_not_text() -> None:
    data = good()
    data["assumptions"]["gap"]["note"] = 3
    with pytest.raises(
        ValueError, match=re.escape("assumptions: gap note must be text")
    ):
        read_assumptions(text_of(data))


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("seed", 1.5, "seed must be a whole number, got 1.5"),
        ("seed", True, "seed must be a whole number, got True"),
        ("seed", "1", "seed must be a whole number, got '1'"),
        ("gap", "x", "gap must be a number, got 'x'"),
        ("gap", False, "gap must be a number, got False"),
        ("budget_levels", 1, "budget_levels must be a list, got 1"),
        ("budget_levels", [1, "a"], "budget_levels must be a number, got 'a'"),
        (
            "budget_levels",
            [],
            "budget_levels must be a non-empty list of positive numbers",
        ),
        (
            "budget_levels",
            [0, 1],
            "budget_levels must be a non-empty list of positive numbers",
        ),
        ("tail_years", -1, "tail_years must be 0 or more"),
        ("rehab_ratio", 1, "rehab_ratio must be above 0 and below 1"),
        ("plan_sample", 0, "plan_sample must be above 0 and at most 1"),
        ("plan_sample", 1.5, "plan_sample must be above 0 and at most 1"),
        ("time_limit", 0, "time_limit must be above 0"),
        ("gap", -1, "gap must be 0 or more"),
        ("min_cases", 0, "min_cases must be 1 or more"),
        ("replace_fallback", 10, "replace_fallback must be a rating from 0 to 9"),
        ("rehab_fallback", -1, "rehab_fallback must be a rating from 0 to 9"),
    ],
)
def test_rejects_bad_values(name: str, value: Any, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        read_assumptions(with_value(name, value))


def test_rejects_non_finite_numbers() -> None:
    text = with_value("gap", 0).replace('"value": 0,', '"value": NaN,')
    with pytest.raises(ValueError, match=re.escape("gap must be finite, got nan")):
        read_assumptions(text)
    text = with_value("time_limit", 0).replace('"value": 0,', '"value": Infinity,')
    with pytest.raises(
        ValueError, match=re.escape("time_limit must be finite, got inf")
    ):
        read_assumptions(text)


@given(
    st.builds(
        Assumptions,
        tail_years=st.integers(0, 50),
        rehab_ratio=st.floats(0.01, 0.99),
        plan_sample=st.floats(0.001, 1.0),
        budget_levels=st.lists(st.floats(0.01, 10), min_size=1, max_size=6).map(tuple),
        time_limit=st.floats(1, 1000),
        gap=st.floats(0, 0.1),
        seed=st.integers(-5, 10**6),
        min_cases=st.integers(1, 5000),
        replace_fallback=st.integers(0, 9),
        rehab_fallback=st.integers(0, 9),
    )
)
@settings(max_examples=60, deadline=None)
def test_round_trip(a: Assumptions) -> None:
    assert read_assumptions(dump_assumptions(a)) == a


@given(st.text(max_size=120))
@settings(max_examples=80, deadline=None)
def test_text_only_raises_value_error(text: str) -> None:
    try:
        read_assumptions(text)
    except ValueError:
        pass


def test_rejects_a_huge_integer_for_a_float_field() -> None:
    text = with_value("gap", 0).replace('"value": 0,', '"value": 1' + "0" * 400 + ",")
    with pytest.raises(
        ValueError, match=re.escape("gap must be finite, got a huge number")
    ):
        read_assumptions(text)


def test_huge_integer_is_fine_for_a_whole_field() -> None:
    text = with_value("seed", 10**400)
    assert read_assumptions(text).seed == 10**400


@pytest.mark.parametrize("name", ["rehab_ratio", "plan_sample", "time_limit", "gap"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_construction_rejects_non_finite(name: str, bad: float) -> None:
    kwargs: dict[str, Any] = {name: bad}
    with pytest.raises(
        ValueError, match=re.escape(f"{name} must be finite, got {bad}")
    ):
        Assumptions(**kwargs)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_construction_rejects_non_finite_budget_level(bad: float) -> None:
    with pytest.raises(
        ValueError, match=re.escape(f"budget_levels must be finite, got {bad}")
    ):
        Assumptions(budget_levels=(1.0, bad))


def test_construction_rejects_a_huge_integer() -> None:
    with pytest.raises(
        ValueError, match=re.escape("time_limit must be finite, got a huge number")
    ):
        Assumptions(time_limit=10**400)


@pytest.mark.parametrize(
    ("levels", "message"),
    [
        (None, "budget_levels must be a list, got None"),
        (5, "budget_levels must be a list, got 5"),
        (("a",), "budget_levels must be a number, got 'a'"),
        ((1.0, None), "budget_levels must be a number, got None"),
        ((True,), "budget_levels must be a number, got True"),
    ],
)
def test_construction_rejects_bad_budget_levels(levels: Any, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        Assumptions(budget_levels=levels)


@pytest.mark.parametrize("bad", [None, True, "0.5"])
def test_construction_rejects_non_numbers(bad: Any) -> None:
    with pytest.raises(
        ValueError, match=re.escape(f"rehab_ratio must be a number, got {bad!r}")
    ):
        Assumptions(rehab_ratio=bad)
