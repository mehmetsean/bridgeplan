import importlib.metadata
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from bridgeplan import measured, panel
from bridgeplan.types import NARROW, Counts, Panel
from outputs_helpers import hand_result
from test_make_site_data import DATA, LEVELS, ROOT, fake, load

FOLDER = ROOT / "examples"
YEARS = range(2012, 2023)


def synthetic(rating_of: Any, n: int = 23) -> Panel:
    """Synthetic bridges, one inspection per year from 2012 to 2022."""
    rows = [(b, y, rating_of(b, y)) for b in range(n) for y in YEARS]
    cols = {
        "bridge": [r[0] for r in rows],
        "year": [r[1] for r in rows],
        "month": [6] * len(rows),
        "rating": [r[2] for r in rows],
        "year_built": [1980] * len(rows),
        "file_year": [r[1] for r in rows],
        "length": [200] * len(rows),
        "deck_width": [100] * len(rows),
        "approach_width": [100] * len(rows),
        "material": [1] * len(rows),
        "nhs": [1] * len(rows),
    }
    for name in NARROW:
        cols.setdefault(name, [0] * len(rows))
    arrays = {k: np.array(v, dtype=NARROW[k]) for k, v in cols.items()}
    names = [("01", f"B{b}") for b in range(n)]
    return panel.from_columns(names, arrays, Counts({}), 1.0, None)


POOR = (0, 4, 5, 9, 20)


def flat(b: int, y: int) -> int:
    return 4 if b in POOR and y >= 2019 else 7


def sliding(b: int, y: int) -> int:
    return max(3, 9 - (y - 2012) // 2 - b % 3)


def test_reliability_on_identical_bridges() -> None:
    out = load().reliability(synthetic(flat), 2016)
    assert out["origin"] == 2016
    assert out["n"] == 23
    assert out["n_poor"] == 5
    bins = out["bins"]
    assert [b["n"] for b in bins] == [3, 3, 3, 2, 2, 2, 2, 2, 2, 2]
    counts = [b["n"] * b["mean_obs"] for b in bins]
    assert counts == pytest.approx([round(c) for c in counts])
    assert sum(counts) == pytest.approx(5)
    preds = [b["mean_pred"] for b in bins]
    assert max(preds) - min(preds) < 1e-9
    assert 0.0 < preds[0] < 1.0


def test_reliability_bin_sizes_follow_the_start_count() -> None:
    out = load().reliability(synthetic(sliding), 2016)
    sizes = [len(a) for a in np.array_split(np.arange(out["n"]), 10)]
    assert [b["n"] for b in out["bins"]] == sizes
    preds = [b["mean_pred"] for b in out["bins"]]
    assert preds == sorted(preds)
    assert sum(b["n"] * b["mean_obs"] for b in out["bins"]) == pytest.approx(
        out["n_poor"]
    )


@pytest.fixture(scope="module")
def plan() -> dict[str, Any]:
    return cast(dict[str, Any], load().plans(synthetic(sliding)))


def test_plans_have_the_years_levels_and_bridges(plan: dict[str, Any]) -> None:
    assert plan["start_year"] == 2023
    assert plan["years"] == list(range(2023, 2033))
    assert plan["bridges"] == 23
    assert plan["levels"] == list(LEVELS)
    assert list(plan["by_level"]) == list(LEVELS)


def test_plan_budgets_scale_with_the_level(plan: dict[str, Any]) -> None:
    base = plan["by_level"]["1"]["yearly_budget"]
    assert base > 0
    for level in LEVELS:
        assert plan["by_level"][level]["yearly_budget"] == pytest.approx(
            float(level) * base
        )


def test_plan_spend_share_and_solver_keys(plan: dict[str, Any]) -> None:
    keys = {"status", "gap", "step", "heuristic", "objective"}
    keys |= {"dual_bound", "options_before", "options_after_prune"}
    for name, level in plan["by_level"].items():
        budget = level["yearly_budget"]
        assert set(level["solver"]) == keys
        assert level["solver"]["status"] == "optimal"
        assert level["solver"]["gap"] <= 0.02
        assert level["solver"]["options_before"] == 460
        none = level["methods"]["do_nothing"]
        assert none["spend"] == [0.0] * 10
        assert none["treated"] == 0
        milp = level["methods"]["milp"]
        assert len(milp["spend"]) == 10
        assert all(0.0 <= v <= budget * (1 + 1e-9) for v in milp["spend"])
        assert (sum(milp["spend"]) > 0) == (name != "0.25")
        assert all(0.0 <= v <= 1.0 for v in milp["share"])
        assert milp["share"][-1] <= none["share"][-1]
        assert 0 <= milp["treated"] <= 23


def test_plan_rows_and_matrix(plan: dict[str, Any]) -> None:
    rows = {r["name"]: r["value"] for r in plan["assumptions"]}
    assert rows["gap"] == "0.02"
    assert rows["time_limit"] == "120"
    assert ("kappa", "Fixed setting.") in {
        (r["name"], r["note"]) for r in plan["assumptions"]
    }
    matrix = plan["matrix"]
    assert matrix[0] == [1.0] + [0.0] * 9
    assert [sum(r) for r in matrix] == pytest.approx([1.0] * 10)


def test_solver_block_copies_the_ladder_result() -> None:
    block = load().solver_block(hand_result("time_limit"))
    assert block["status"] == "time_limit"
    assert block["objective"] == 7.5
    assert block["dual_bound"] == 7.5
    assert block["options_before"] == 4
    assert block["options_after_prune"] == 3


def test_build_data_collects_the_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    script = load()
    seen: list[int] = []

    def reliability(data: Panel, origin: int) -> dict[str, Any]:
        seen.append(origin)
        return {"origin": origin}

    monkeypatch.setattr(script, "reliability", reliability)
    monkeypatch.setattr(script, "plans", lambda data: {"marker": 1})
    out = script.build_data(FOLDER)
    packaged = measured.load_packaged()
    assert out["schema"] == 1
    assert out["plans"] == {"marker": 1}
    assert seen == [2016, 2019]
    assert out["forecasts"]["reliability"] == [{"origin": 2016}, {"origin": 2019}]
    assert out["highspy"] == importlib.metadata.version("highspy")
    assert out["panel"] == {k: packaged["panel"][k] for k in ("rows", "bridges")}
    assert out["forecasts"]["metrics"] == list(script.METRICS)
    assert [w["origin"] for w in out["forecasts"]["windows"]] == [2016, 2019, 2022]
    assert out["sample"] == 0.0025


def test_build_data_refuses_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    script = load()
    monkeypatch.setattr(script, "reliability", lambda d, o: {"x": 1})
    monkeypatch.setattr(script, "plans", lambda d: {"x": float("nan")})
    with pytest.raises(ValueError, match="Out of range float values"):
        script.build_data(FOLDER)


def test_default_path_is_site_data_json() -> None:
    assert load().default_path() == ROOT / "site" / "data.json"


def test_committed_json_hand_derived_values() -> None:
    data = json.loads(DATA.read_text(encoding="ascii"))
    for table in data["forecasts"]["reliability"]:
        n = table["n"]
        sizes = [len(a) for a in np.array_split(np.arange(n), 10)]
        assert [b["n"] for b in table["bins"]] == sizes
    base = data["plans"]["by_level"]["1"]["yearly_budget"]
    for level in LEVELS:
        got = data["plans"]["by_level"][level]["yearly_budget"]
        assert got == pytest.approx(float(level) * base)
    matrix = data["plans"]["matrix"]
    assert matrix[0] == [1.0] + [0.0] * 9
    assert data["plans"]["years"] == list(range(2026, 2036))
    assert data["plans"]["start_year"] == 2026
    for window in data["forecasts"]["windows"]:
        assert window["n_test"] > window["n_work"] > 0


def written(tmp_path: Path, data: dict[str, Any]) -> list[str]:
    out = tmp_path / "d.json"
    script = load()
    out.write_text(script.dump(data), "ascii")
    return ["--examples", str(FOLDER), "--out", str(out)]


def level_data(
    status: str, objective: float, bound: float, gap: float = 0.01
) -> dict[str, Any]:
    solver = {"status": status, "gap": gap, "step": "s", "heuristic": False}
    solver.update(objective=objective, dual_bound=bound, options_before=40)
    return {"solver": solver, "methods": {"milp": {"avoided": objective}}}


def solver_data(
    status: str, objective: float, bound: float, gap: float = 0.01
) -> dict[str, Any]:
    levels = {
        "1": level_data(status, objective, bound, gap),
        "2": level_data("optimal", 50.0, 50.2),
    }
    return {"plans": {"by_level": levels}}


def run_check(
    tmp_path: Path, old: dict[str, Any], new: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    script = load()
    args = written(tmp_path, old)
    return cast(int, script.main(["--check", *args], lambda f: new)), new


def test_a_time_limit_inside_the_gap_is_accepted_with_a_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    code, _ = run_check(tmp_path, old, solver_data("time_limit", 99.5, 101.0))
    assert code == 0
    err = capsys.readouterr().err
    assert "level 1: status time_limit accepted" in err
    assert "depends on machine speed" in err
    assert "the MILP row is not compared" in err


def test_the_tolerance_is_two_percent_of_the_recorded_objective(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    assert run_check(tmp_path, old, solver_data("time_limit", 98.1, 101.0))[0] == 0
    assert run_check(tmp_path, old, solver_data("time_limit", 97.9, 101.0))[0] == 1
    assert "/plans/by_level/1/solver is outside the gap" in capsys.readouterr().err


def test_a_wide_gap_of_the_new_run_does_not_widen_the_tolerance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    new = solver_data("time_limit", 61.0, 160.0, gap=0.4)
    assert run_check(tmp_path, old, new)[0] == 1
    assert "outside the gap" in capsys.readouterr().err


def test_a_bound_below_the_recorded_objective_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    assert run_check(tmp_path, old, solver_data("time_limit", 100.0, 50.0))[0] == 1
    assert "outside the gap" in capsys.readouterr().err


def test_an_objective_above_the_recorded_bound_fails(tmp_path: Path) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    assert run_check(tmp_path, old, solver_data("time_limit", 100.6, 101.0))[0] == 1


def test_a_bound_that_is_not_finite_fails(tmp_path: Path) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    new = solver_data("time_limit", 100.0, float("inf"))
    assert load().relax_solver(old, new)[0] == [
        "/plans/by_level/1/solver is outside the gap"
    ]


@pytest.mark.parametrize(
    ("was", "now"),
    [
        ("optimal", "infeasible"),
        ("optimal", "error"),
        ("time_limit", "optimal"),
    ],
)
def test_only_optimal_to_time_limit_is_relaxed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], was: str, now: str
) -> None:
    old = solver_data(was, 100.0, 100.5)
    assert run_check(tmp_path, old, solver_data(now, 100.0, 100.5))[0] == 1
    err = capsys.readouterr().err
    assert "/plans/by_level/1/solver/status" in err
    assert "accepted" not in err


def test_option_counts_are_still_compared_for_a_relaxed_level(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    new = solver_data("time_limit", 100.0, 101.0)
    new["plans"]["by_level"]["1"]["solver"]["options_before"] = 1
    assert run_check(tmp_path, old, new)[0] == 1
    assert "/plans/by_level/1/solver/options_before" in capsys.readouterr().err


def test_every_level_at_the_time_limit_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    new = solver_data("time_limit", 100.0, 101.0)
    new["plans"]["by_level"]["2"] = level_data("time_limit", 50.0, 50.3)
    assert run_check(tmp_path, old, new)[0] == 1
    assert "every budget level ended at the time limit" in capsys.readouterr().err


def test_other_differences_still_fail_next_to_a_status_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    new = solver_data("time_limit", 100.0, 101.0)
    new["extra"] = 1
    assert run_check(tmp_path, old, new)[0] == 1
    assert "/extra is new" in capsys.readouterr().err


def test_a_malformed_level_leaves_the_new_data_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = solver_data("optimal", 100.0, 100.5)
    new = solver_data("time_limit", 100.0, 101.0)
    del old["plans"]["by_level"]["2"]["solver"]
    del new["plans"]["by_level"]["2"]["solver"]
    new["plans"]["by_level"]["1"]["methods"]["milp"]["avoided"] = 5.0
    code, after = run_check(tmp_path, old, new)
    assert code == 1
    assert after["plans"]["by_level"]["1"]["solver"]["status"] == "time_limit"
    err = capsys.readouterr().err
    assert "/plans/by_level/1/solver/status" in err
    assert "/plans/by_level/1/methods/milp/avoided" in err
    assert "accepted" not in err


def test_a_file_without_plans_falls_back_to_the_plain_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    args = written(tmp_path, solver_data("optimal", 100.0, 100.5))
    assert script.main(["--check", *args], fake) == 1
    assert "make_site_data:" in capsys.readouterr().err


def test_an_equal_status_needs_no_relaxing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    data = solver_data("optimal", 100.0, 100.5)
    args = written(tmp_path, data)
    assert script.main(["--check", *args], lambda f: data) == 0
    assert "accepted" not in capsys.readouterr().err
