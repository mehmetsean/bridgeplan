import csv
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from bridgeplan import measured
from outputs_helpers import hand_result

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "site" / "data.json"
LEVELS = ("0.25", "0.5", "1", "1.5", "2")
METHODS = ("do_nothing", "worst_first", "worst_first_menu", "greedy_ratio", "milp")


def load() -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "make_site_data", SCRIPTS / "make_site_data.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake(folder: Path) -> dict[str, Any]:
    return {"schema": 1, "n": 3, "status": "optimal", "x": 0.5, "rows": [1, 2.5]}


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    out = tmp_path / "examples"
    shutil.copytree(ROOT / "examples", out)
    return out


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(DATA.read_text(encoding="ascii")))


def test_build_then_check(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "d.json"
    args = ["--examples", str(copy), "--out", str(out)]
    assert script.main(["build", *args], fake) == 0
    assert json.loads(out.read_text(encoding="ascii")) == fake(copy)
    assert script.main(["--check", *args], fake) == 0
    assert "matches" in capsys.readouterr().out


def test_check_accepts_a_float_inside_1e_6_and_nothing_else(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "d.json"
    args = ["--examples", str(copy), "--out", str(out)]
    script.main(["build", *args], fake)

    def near(folder: Path) -> dict[str, Any]:
        return {**fake(folder), "x": 0.5 + 5e-7}

    assert script.main(["--check", *args], near) == 0

    def far(folder: Path) -> dict[str, Any]:
        return {**fake(folder), "x": 0.5 + 2e-6}

    assert script.main(["--check", *args], far) == 1
    assert "/x is" in capsys.readouterr().err


def test_check_reports_status_count_and_shape_changes(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "d.json"
    args = ["--examples", str(copy), "--out", str(out)]
    script.main(["build", *args], fake)

    def moved(folder: Path) -> dict[str, Any]:
        return {
            "schema": 1,
            "n": 4,
            "status": "time_limit",
            "x": 0.5,
            "rows": [1, 2.5, 3],
            "extra": 1,
        }

    assert script.main(["--check", *args], moved) == 1
    err = capsys.readouterr().err
    for part in (
        "/n is 4",
        "/status is 'time_limit'",
        "/rows has 3 items",
        "/extra is new",
    ):
        assert part in err
    assert script.main(["--check", *args], lambda f: {"schema": 1}) == 1
    assert "/status is missing" in capsys.readouterr().err


def test_an_int_is_not_a_float_and_a_bool_is_not_an_int() -> None:
    script = load()
    assert script.compare(3, 3) == []
    assert script.compare(3, 3.0) == []
    assert script.compare(True, 1) != []
    assert script.compare("a", "b") != []
    assert script.compare(1.0, True) != []


def test_long_problem_lists_are_cut(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "d.json"
    args = ["--examples", str(copy), "--out", str(out)]
    script.main(["build", *args], fake)

    def many(folder: Path) -> dict[str, Any]:
        return {**fake(folder), **{f"k{i}": i for i in range(40)}}

    assert script.main(["--check", *args], many) == 1
    assert "more" in capsys.readouterr().err


def test_changed_examples_fail_both_commands(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    (copy / "panel_sample.csv").write_text("changed\n", encoding="ascii")
    args = ["--examples", str(copy), "--out", str(tmp_path / "d.json")]
    assert script.main(["--check", *args], fake) == 1
    assert script.main(["build", *args], fake) == 1
    assert "sha256" in capsys.readouterr().err


def test_missing_and_broken_json_are_clear_errors(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "d.json"
    args = ["--examples", str(copy), "--out", str(out)]
    assert script.main(["--check", *args], fake) == 1
    assert "make_site_data:" in capsys.readouterr().err
    out.write_text("{", encoding="ascii")
    assert script.main(["--check", *args], fake) == 1
    assert "make_site_data:" in capsys.readouterr().err


def test_no_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as e:
        load().main([], fake)
    assert e.value.code == 2


def test_level_block_from_a_hand_made_result() -> None:
    block = load().level_block(hand_result())
    assert block["yearly_budget"] == 100.0
    row = block["methods"]["milp"]
    assert row["spend"] == [40.5, 100.0] + [0.0] * 8
    assert row["share"] == pytest.approx([k / 40 for k in range(1, 11)])
    assert row["avoided"] == {"estimate": 7.5, "lower": 6.0, "upper": 9.0}
    assert row["per_dollar"] == {"estimate": 0.05, "lower": 0.04, "upper": 0.06}
    assert row["treated"] == 2
    solver = block["solver"]
    assert solver["status"] == "optimal"
    assert solver["step"] == "milp_optimal"
    assert solver["heuristic"] is False
    assert solver["options_before"] == 4
    assert solver["options_after_prune"] == 3
    assert "seconds" not in solver


def test_forecast_windows_read_the_recorded_scores() -> None:
    script = load()
    block = measured.load_packaged()
    windows = script.forecast_windows(block)
    assert [w["origin"] for w in windows] == [2016, 2019, 2022]
    first = windows[0]
    assert first["n_test"] == 2421
    assert first["n_work"] == 48
    assert first["work_share"] == pytest.approx(48 / 2421, abs=1e-4)
    pers = block["baselines"]["windows"]["2016"]["bootstrap"]["metrics"]["persistence"]
    assert first["models"]["persistence"]["rps"] == pers["rps"]
    assert set(first["models"]) == set(script.MODELS)


def test_committed_json_has_the_five_levels_and_methods(data: dict[str, Any]) -> None:
    plans = data["plans"]
    assert data["schema"] == 1
    assert data["sample"] == 0.0025
    assert plans["levels"] == list(LEVELS)
    assert set(plans["by_level"]) == set(LEVELS)
    assert len(plans["years"]) == 10
    for level in LEVELS:
        assert set(plans["by_level"][level]["methods"]) == set(METHODS)


def test_shares_are_between_zero_and_one(data: dict[str, Any]) -> None:
    seen = 0
    for block in data["plans"]["by_level"].values():
        for row in block["methods"].values():
            assert len(row["share"]) == 10
            assert all(0.0 <= v <= 1.0 for v in row["share"])
            seen += 1
    assert seen == 25
    for window in data["forecasts"]["windows"]:
        assert 0.0 <= window["work_share"] <= 1.0
        assert window["work_share"] == pytest.approx(
            window["n_work"] / window["n_test"], abs=1e-9
        )


def test_do_nothing_share_never_falls_and_has_no_spend(data: dict[str, Any]) -> None:
    for block in data["plans"]["by_level"].values():
        none = block["methods"]["do_nothing"]
        assert none["spend"] == [0.0] * 10
        assert none["treated"] == 0
        assert none["avoided"]["estimate"] == 0.0
        share = none["share"]
        assert all(b >= a for a, b in zip(share, share[1:], strict=False))


def test_every_method_ends_below_do_nothing(data: dict[str, Any]) -> None:
    for block in data["plans"]["by_level"].values():
        none = block["methods"]["do_nothing"]["share"]
        for name in METHODS[1:]:
            assert block["methods"][name]["share"][-1] < none[-1]


def test_milp_is_not_worse_than_the_baselines(data: dict[str, Any]) -> None:
    for level, block in data["plans"]["by_level"].items():
        solver = block["solver"]
        top = block["methods"]["milp"]["avoided"]["estimate"]
        assert solver["status"] == "optimal", level
        assert top == pytest.approx(solver["objective"], rel=1e-9)
        for name in METHODS[1:4]:
            other = block["methods"][name]["avoided"]["estimate"]
            assert other <= top * (1 + solver["gap"]) + 1e-6
            assert other <= solver["dual_bound"] + 1e-6
        assert top <= solver["dual_bound"] + 1e-6
        assert solver["gap"] <= 0.02


def test_spend_stays_inside_the_yearly_budget(data: dict[str, Any]) -> None:
    base = None
    for level, block in data["plans"]["by_level"].items():
        budget = block["yearly_budget"]
        per_level = budget / float(level)
        base = base or per_level
        assert per_level == pytest.approx(base)
        for name in METHODS:
            assert all(
                v <= budget * (1 + 1e-9) for v in block["methods"][name]["spend"]
            )
    assert base is not None and base > 0


def test_intervals_hold_their_estimates(data: dict[str, Any]) -> None:
    for block in data["plans"]["by_level"].values():
        for name in METHODS[1:]:
            row = block["methods"][name]
            for key in ("avoided", "per_dollar"):
                box = row[key]
                assert box["lower"] <= box["estimate"] <= box["upper"]
            assert row["per_dollar"]["estimate"] > 0
    for window in data["forecasts"]["windows"]:
        for scores in window["models"].values():
            for box in scores.values():
                assert box["lower"] <= box["estimate"] <= box["upper"]


def test_matrix_rows_sum_to_one_and_every_cell_holds_a_value(
    data: dict[str, Any],
) -> None:
    matrix = data["plans"]["matrix"]
    assert len(matrix) == 10
    for i, row in enumerate(matrix):
        assert len(row) == 10
        assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in row)
        assert sum(row) == pytest.approx(1.0, abs=1e-9)
        assert all(v == 0.0 for v in row[i + 2 :])


def test_reliability_bins_cover_every_start(data: dict[str, Any]) -> None:
    tables = data["forecasts"]["reliability"]
    assert [t["origin"] for t in tables] == [2016, 2019]
    for table in tables:
        bins = table["bins"]
        assert len(bins) == 10
        assert sum(b["n"] for b in bins) == table["n"]
        assert [b["mean_pred"] for b in bins] == sorted(b["mean_pred"] for b in bins)
        assert all(0.0 <= b["mean_obs"] <= 1.0 for b in bins)
        total = sum(b["n"] * b["mean_obs"] for b in bins)
        assert total == pytest.approx(table["n_poor"], abs=1e-6)


def test_the_assumptions_name_the_demo_gap(data: dict[str, Any]) -> None:
    rows = {r["name"]: r["value"] for r in data["plans"]["assumptions"]}
    assert rows["gap"] == "0.02"
    assert rows["rehab_ratio"] == "0.68"
    assert rows["kappa"] == "50.0"
    assert "em_steps" in rows


def test_the_file_holds_no_bridge_id(data: dict[str, Any]) -> None:
    text = json.dumps(data)
    pairs = structure_ids()
    assert len(pairs) > 2000
    strings = all_strings(data)
    assert strings
    for state, structure in pairs:
        for s in strings:
            assert structure not in s, structure
            assert f"{state}{structure}" not in s
    assert not re.search(r"structure|bridge_id|\"state\"", text)


def structure_ids() -> set[tuple[str, str]]:
    with (ROOT / "examples" / "panel_sample.csv").open(
        newline="", encoding="ascii"
    ) as f:
        return {(r["state"], r["structure"]) for r in csv.DictReader(f)}


def all_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [k, *all_strings(v)]]
    if isinstance(value, list):
        return [s for v in value for s in all_strings(v)]
    return []
