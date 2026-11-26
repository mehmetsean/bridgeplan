import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bridgeplan import full_run, measured, panel
from bridgeplan.assumptions import load_assumptions
from bridgeplan.bootstrap import Interval
from bridgeplan.markov import EmControl
from bridgeplan.plan_inputs import load_unit_costs
from bridgeplan.types import Panel
from outputs_helpers import hand_result, tiny_panel

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SMALL = measured.Settings(
    kappas=(0.0,),
    control=EmControl(tol=None, max_steps=10),
    draws=20,
    origins=(2022,),
    multi_origins=(2016,),
)
QUICK = replace(load_assumptions(), time_limit=60.0, gap=0.0, min_cases=1)


def small_settings(levels: tuple[float, ...] = (0.5, 1.0)) -> full_run.FullSettings:
    return full_run.FullSettings(0.5, 0.25, levels, SMALL, QUICK)


def fake_clock() -> Any:
    ticks = iter([0.0, 10.0, 25.0, 45.04])
    return lambda: next(ticks)


def two_files(folder: Path) -> dict[int, Path]:
    (folder / "2020.zip").write_bytes(b"abc")
    (folder / "2021.zip").write_bytes(b"defgh")
    return {2021: folder / "2021.zip", 2020: folder / "2020.zip"}


def builder(calls: list[tuple[float, int | None]], small: Panel | None = None) -> Any:
    data = measured.read_examples(EXAMPLES)
    tiny = tiny_panel() if small is None else small

    def build(zips: Any, sample: float, max_file_year: int | None) -> Panel:
        calls.append((sample, max_file_year))
        if sample == 0.25:
            return tiny
        if max_file_year is None:
            return data
        return panel.restrict_dates(data, max_file_year)

    return build


def test_to_bytes_reads_kilobytes_on_linux_and_bytes_on_macos() -> None:
    assert full_run.to_bytes(5, "darwin") == 5
    assert full_run.to_bytes(5, "linux") == 5120
    assert full_run.peak_rss_bytes() > 1_000_000


def test_finite_turns_an_open_value_into_none() -> None:
    assert full_run.finite(2.5) == 2.5
    assert full_run.finite(float("inf")) is None
    assert full_run.finite(float("nan")) is None
    assert full_run.interval(Interval(1.0, 0.5, 2.0)) == {
        "estimate": 1.0,
        "lower": 0.5,
        "upper": 2.0,
    }


def test_level_block_holds_the_hand_values() -> None:
    got = full_run.level_block(hand_result())
    assert got["yearly_budget"] == 100.0
    assert got["methods"] == {
        "milp": {
            "avoided": {"estimate": 7.5, "lower": 6.0, "upper": 9.0},
            "per_dollar": {"estimate": 0.05, "lower": 0.04, "upper": 0.06},
            "treated": 2,
            "spend": 140.5,
            "share_year10": 0.25,
            "share_mean": pytest.approx(0.1375),
        }
    }
    assert got["solver"] == {
        "status": "optimal",
        "step": "milp_optimal",
        "heuristic": False,
        "objective": 7.5,
        "nodes": 3,
        "seconds": 0.2,
        "dual_bound": 7.5,
        "gap": 0.0,
        "lp_bound": 7.5,
        "fractional": 1,
        "options_before": 4,
        "options_after_prune": 3,
        "options_after_fixing": 3,
    }


def test_level_block_writes_an_open_bound_as_none() -> None:
    result = hand_result("time_limit")
    milp = replace(result.milp, dual_bound=float("inf"), gap=float("inf"))
    solver = full_run.level_block(replace(result, milp=milp))["solver"]
    assert (solver["dual_bound"], solver["gap"]) == (None, None)
    assert solver["status"] == "time_limit"


def test_compute_builds_every_panel_once_and_records_the_run(tmp_path: Path) -> None:
    calls: list[tuple[float, int | None]] = []
    zips = two_files(tmp_path)
    hashes = {2020: "aa", 2021: "bb"}
    notes: list[str] = []
    block = full_run.compute(
        zips, hashes, small_settings(), builder(calls), fake_clock(), note=notes.append
    )
    assert notes == [
        "building the panels",
        "panels done in 10 s, scoring the forecasts",
        "scores done in 15 s, planning",
    ]
    assert calls == [(0.5, None), (0.5, 2016), (0.5, 2022), (0.25, None)]
    assert block["inputs"] == {
        "sample": 0.5,
        "plan_sample": 0.25,
        "years": [2020, 2021],
        "sha256": {"2020": "aa", "2021": "bb"},
        "zip_bytes": 8,
    }
    assert block["run"]["seconds"] == {
        "checks": 0.0,
        "panels": 10.0,
        "evaluate": 15.0,
        "plan": 20.0,
        "total": 45.0,
    }
    assert block["run"]["peak_rss_bytes"] > 1_000_000
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", block["run"]["python"])
    assert sorted(block["run"]) == [
        "highspy",
        "machine",
        "numpy",
        "peak_rss_bytes",
        "python",
        "seconds",
    ]
    assert block["settings"]["draws"] == 20
    assert block["panel"]["bridges"] == measured.read_examples(EXAMPLES).n_bridges
    plan = block["plan"]
    assert (plan["start_year"], plan["time_limit"], plan["gap"]) == (2026, 60.0, 0.0)
    assert (plan["seed"], plan["tail_years"]) == (QUICK.seed, QUICK.tail_years)
    assert 0 < plan["bridges"] <= 150
    assert list(plan["levels"]) == ["0.5", "1"]
    for level in plan["levels"].values():
        methods, solver = level["methods"], level["solver"]
        assert solver["status"] == "optimal"
        assert sorted(methods) == [
            "do_nothing",
            "greedy_ratio",
            "milp",
            "worst_first",
            "worst_first_menu",
        ]
        best = methods["milp"]["avoided"]["estimate"]
        assert best == pytest.approx(solver["objective"])
        assert best > 0
        for name in ("worst_first", "worst_first_menu", "greedy_ratio"):
            assert methods[name]["avoided"]["estimate"] <= best + 1e-9
        assert methods["do_nothing"]["spend"] == 0.0
        assert methods["milp"]["spend"] <= 10 * level["yearly_budget"] + 1e-6
    low, high = plan["levels"]["0.5"], plan["levels"]["1"]
    assert high["yearly_budget"] == pytest.approx(2 * low["yearly_budget"])
    assert json.loads(json.dumps(block, allow_nan=False)) == block
    assert full_run.compare_full(block, block) == []
    lines = full_run.summary_lines(block)
    assert lines[0] == f"plan: {plan['bridges']} bridges from 2026"
    assert lines[1].startswith("level 0.5: solver optimal, gap 0, step ")
    assert "; share of the MILP value: worst_first " in lines[1]
    assert ", worst_first_menu 0." in lines[1]
    assert lines[-1].startswith("run: 45 s, peak memory ")
    assert lines[-1].endswith(" GB, zips 0.00 GB")


def test_compute_counts_the_checks_before_it_in_the_total(tmp_path: Path) -> None:
    block = full_run.compute(
        two_files(tmp_path),
        {2020: "aa", 2021: "bb"},
        small_settings((1.0,)),
        builder([]),
        fake_clock(),
        started=-5.0,
    )
    assert block["run"]["seconds"] == {
        "checks": 5.0,
        "panels": 10.0,
        "evaluate": 15.0,
        "plan": 20.0,
        "total": 50.0,
    }
    assert list(block["plan"]["levels"]) == ["1"]


def test_compute_needs_inspections_in_the_last_window(tmp_path: Path) -> None:
    data = measured.read_examples(EXAMPLES)
    old = panel.restrict_dates(data, 2020)
    text = (
        "the panel has no inspections in 2025."
        " Run bridgeplan fetch for 2000 to 2025 first."
    )
    with pytest.raises(measured.MeasuredError, match=re.escape(text)):
        full_run.compute({}, {}, small_settings(), lambda z, s, y: old)
    empty = panel.restrict_dates(data, 1900)
    assert len(empty) == 0
    with pytest.raises(measured.MeasuredError, match=re.escape(text)):
        full_run.compute({}, {}, small_settings(), lambda z, s, y: empty)


def test_compute_refuses_a_bad_level_before_any_build() -> None:
    calls: list[tuple[float, int | None]] = []
    text = "level must be above 0 and finite, got -1.0"
    with pytest.raises(ValueError, match=re.escape(text)):
        full_run.compute({}, {}, small_settings((1.0, -1.0)), builder(calls))
    assert calls == []


def test_plan_block_needs_rows() -> None:
    empty = panel.restrict_dates(measured.read_examples(EXAMPLES), 1900)
    with pytest.raises(
        measured.MeasuredError, match=re.escape("the plan panel has no inspections")
    ):
        full_run.plan_block(empty, QUICK, (1.0,), load_unit_costs())


def test_default_settings_are_the_readme_settings() -> None:
    s = full_run.FullSettings()
    assert (s.sample, s.plan_sample, s.levels) == (0.10, 0.05, (0.5, 1.0, 2.0))
    assert s.evaluation is measured.FULL_SETTINGS
    assert s.assumed is None
    assert set(s.levels) <= set(load_assumptions().budget_levels)


def test_summary_lines_show_an_open_gap_and_a_zero_plan() -> None:
    zero = {"avoided": {"estimate": 0.0}}
    block = {
        "inputs": {"zip_bytes": 1_360_000_000},
        "run": {"seconds": {"total": 99.6}, "peak_rss_bytes": 1_234_000_000},
        "plan": {
            "bridges": 7,
            "start_year": 2026,
            "levels": {
                "1": {
                    "solver": {"status": "time_limit", "gap": None, "step": "x"},
                    "methods": {
                        "milp": zero,
                        "worst_first": zero,
                        "worst_first_menu": zero,
                        "greedy_ratio": zero,
                    },
                }
            },
        },
    }
    assert full_run.summary_lines(block) == [
        "plan: 7 bridges from 2026",
        "level 1: solver time_limit, gap open, step x; share of the MILP value: n/a",
        "run: 100 s, peak memory 1.23 GB, zips 1.36 GB",
    ]


def test_close_is_relative_above_one_and_exact_for_counts_and_text() -> None:
    assert full_run.close(1000.0, 1000.0009, "/a") == []
    assert full_run.close(1000.0, 1000.0011, "/a") == [
        "/a is 1000.0011, expected 1000.0"
    ]
    assert full_run.close(0.5, 0.5000009, "/a") == []
    assert full_run.close(0.5, 0.5000011, "/a") == ["/a is 0.5000011, expected 0.5"]
    assert full_run.close(3, 4, "/a") == ["/a is 4, expected 3"]
    assert full_run.close("x", "y", "/a") == ["/a is 'y', expected 'x'"]
    assert full_run.close(True, 1.0, "/a") == ["/a is 1.0, expected True"]
    assert full_run.close({"k": 1, "old": 2}, {"k": 1, "new": 2}, "/a") == [
        "/a/new is new",
        "/a/old is missing",
    ]
    assert full_run.close({"k": {"j": 2.0}}, {"k": {"j": 2.1}}, "") == [
        "/k/j is 2.1, expected 2.0"
    ]


def test_under_allows_an_open_bound_and_the_tolerance_only() -> None:
    assert full_run.under(10.0, None)
    assert full_run.under(1000.0, 1000.0)
    assert full_run.under(1000.0009, 1000.0)
    assert not full_run.under(1000.0011, 1000.0)


def solver(objective: float, bound: float | None, status: str = "time_limit") -> Any:
    step = "milp_optimal" if status == "optimal" else "fix_and_solve"
    gap = None if bound is None else (bound - objective) / objective
    return {
        "status": status,
        "step": step,
        "objective": objective,
        "dual_bound": bound,
        "gap": gap,
        "options_before": 40,
        "options_after_prune": 30,
    }


def method(value: float, share: float = 0.25) -> dict[str, Any]:
    return {
        "avoided": {"estimate": value},
        "treated": 2,
        "spend": 400.0,
        "share_year10": share,
    }


def plan_of(objective: float, bound: float | None, greedy: float = 90.0) -> Any:
    return {
        "bridges": 5,
        "levels": {
            "1": {
                "yearly_budget": 50.0,
                "solver": solver(objective, bound),
                "methods": {"milp": method(objective), "greedy_ratio": method(greedy)},
            }
        },
    }


def test_compare_solver_checks_each_plan_against_the_other_bound() -> None:
    old = solver(100.0, 101.0)
    assert full_run.compare_solver(old, solver(100.5, 100.8, "time_limit"), "/p") == []
    assert full_run.compare_solver(old, solver(101.5, 102.0), "/p") == [
        "/p/solver/objective is above the recorded bound"
    ]
    assert full_run.compare_solver(old, solver(99.0, 99.5), "/p") == [
        "/p/solver/dual_bound is below the recorded objective"
    ]
    assert full_run.compare_solver(old, solver(99.0, None), "/p") == [
        "/p/solver/dual_bound is open, the recorded one is not"
    ]
    open_bound = solver(100.0, None)
    assert full_run.compare_solver(open_bound, solver(99.0, None), "/p") == []
    other = {**solver(100.0, 101.0), "options_after_prune": 31}
    assert full_run.compare_solver(old, other, "/p") == [
        "/p/solver/options_after_prune is 31, expected 30"
    ]


def test_compare_plan_skips_the_milp_row_and_checks_the_rest() -> None:
    old = plan_of(100.0, 101.0)
    assert full_run.compare_plan(old, plan_of(100.7, 100.9)) == []
    assert old["levels"]["1"]["methods"]["milp"] == method(100.0)
    assert full_run.compare_plan(old, plan_of(100.0, 101.0, greedy=91.0)) == [
        "/plan/levels/1/methods/greedy_ratio/avoided/estimate is 91.0, expected 90.0"
    ]
    moved = plan_of(100.0, 101.0)
    moved["bridges"] = 6
    assert full_run.compare_plan(old, moved) == ["/plan/bridges is 6, expected 5"]
    other = plan_of(100.0, 101.0)
    other["levels"]["2"] = other["levels"].pop("1")
    assert full_run.compare_plan(old, other) == ["/plan/levels has other budget levels"]


def level_of(objective: float = 100.0) -> dict[str, Any]:
    return dict(plan_of(objective, 101.0)["levels"]["1"])


def test_check_milp_passes_a_sound_result() -> None:
    assert full_run.check_milp(level_of(), "/p") == []
    done = level_of()
    done["solver"] = solver(100.0, 100.0, "optimal")
    assert full_run.check_milp(done, "/p") == []
    open_bound = level_of()
    open_bound["solver"] = solver(100.0, None)
    assert full_run.check_milp(open_bound, "/p") == []


def test_check_milp_needs_a_known_status_with_its_step() -> None:
    bad = level_of()
    bad["solver"]["status"] = "infeasible"
    assert full_run.check_milp(bad, "/p") == [
        "/p/solver has status 'infeasible' with step 'fix_and_solve'"
    ]
    bad["solver"]["status"] = "optimal"
    assert full_run.check_milp(bad, "/p") == [
        "/p/solver has status 'optimal' with step 'fix_and_solve'"
    ]


def test_check_milp_needs_the_row_value_to_be_the_objective() -> None:
    bad = level_of()
    bad["methods"]["milp"] = method(300.0)
    assert full_run.check_milp(bad, "/p") == [
        "/p/methods/milp/avoided/estimate is 300.0, expected 100.0"
    ]
    near = level_of()
    near["methods"]["milp"] = method(100.00009)
    assert full_run.check_milp(near, "/p") == []


def test_check_milp_needs_at_least_the_greedy_value() -> None:
    low = level_of()
    low["methods"]["greedy_ratio"] = method(100.0002)
    assert full_run.check_milp(low, "/p") == [
        "/p/solver/objective is below the greedy ratio value"
    ]
    tie = level_of()
    tie["methods"]["greedy_ratio"] = method(100.00009)
    assert full_run.check_milp(tie, "/p") == []


def test_check_milp_needs_spend_within_the_plan_years_budget() -> None:
    edge = level_of()
    edge["methods"]["milp"]["spend"] = 500.0
    assert full_run.check_milp(edge, "/p") == []
    over = level_of()
    over["methods"]["milp"]["spend"] = 501.0
    assert full_run.check_milp(over, "/p") == [
        "/p/methods/milp/spend is above the budget"
    ]


def test_check_milp_needs_a_bound_and_gap_that_agree() -> None:
    above = level_of()
    above["solver"]["dual_bound"] = 99.0
    assert full_run.check_milp(above, "/p")[0] == (
        "/p/solver/objective is above its own bound"
    )
    no_gap = level_of()
    no_gap["solver"]["gap"] = None
    assert full_run.check_milp(no_gap, "/p") == ["/p/solver/gap is None, expected 0.01"]
    open_gap = level_of()
    open_gap["solver"]["dual_bound"] = None
    assert full_run.check_milp(open_gap, "/p") == [
        "/p/solver/gap is 0.01, expected None"
    ]


def test_compare_plan_checks_the_milp_row_when_the_value_is_the_same() -> None:
    old = plan_of(100.0, 101.0)
    new = plan_of(100.0, 101.0)
    new["levels"]["1"]["methods"]["milp"]["share_year10"] = 0.3
    assert full_run.compare_plan(old, new) == [
        "/plan/levels/1/methods/milp/share_year10 is 0.3, expected 0.25"
    ]
    moved = plan_of(100.5, 101.0)
    moved["levels"]["1"]["methods"]["milp"]["share_year10"] = 0.3
    assert full_run.compare_plan(old, moved) == []


def test_compare_plan_reports_a_broken_milp_result() -> None:
    new = plan_of(100.0, 101.0)
    level = new["levels"]["1"]
    level["solver"].update(objective=0.0, dual_bound=None, gap=None)
    level["solver"]["status"] = "infeasible"
    level["methods"]["milp"]["spend"] = 1e18
    assert full_run.compare_plan(plan_of(100.0, 101.0), new) == [
        "/plan/levels/1/solver has status 'infeasible' with step 'fix_and_solve'",
        "/plan/levels/1/methods/milp/avoided/estimate is 100.0, expected 0.0",
        "/plan/levels/1/solver/objective is below the greedy ratio value",
        "/plan/levels/1/methods/milp/spend is above the budget",
        "/plan/levels/1/solver/dual_bound is open, the recorded one is not",
    ]


@pytest.mark.parametrize("bad", [None, [], {"levels": 3}, {"levels": {"1": {}}}])
def test_compare_plan_reports_another_layout(bad: Any) -> None:
    got = full_run.compare_plan(plan_of(100.0, 101.0), bad)
    assert len(got) == 1
    assert got[0].startswith("/plan has another layout: ")
    got = full_run.compare_plan(bad, plan_of(100.0, 101.0))
    assert got[0].startswith("/plan has another layout: ")


def full_block(objective: float = 100.0) -> dict[str, Any]:
    return {
        "schema": 1,
        "settings": {"draws": 5},
        "panel": {"rows": 9},
        "baselines": {"a": 0.5},
        "chain": {"b": 0.25},
        "inputs": {"sample": 0.1, "years": [2000]},
        "plan": plan_of(objective, 101.0),
        "run": {"seconds": {"total": 5.0}},
    }


def test_compare_full_ignores_the_run_record_and_checks_the_rest() -> None:
    old = full_block()
    new = full_block(100.4)
    new["run"] = {"seconds": {"total": 99.0}}
    assert full_run.compare_full(old, new) == []
    new["inputs"]["sample"] = 0.05
    new["chain"]["b"] = 0.26
    new["panel"]["rows"] = 8
    assert full_run.compare_full(old, new) == [
        "/panel/rows is 8, expected 9",
        "/chain/b is 0.26, expected 0.25 within 1e-06",
        "/inputs/sample is 0.05, expected 0.1 within 0.0",
    ]


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return Path(".")


def test_load_full_reads_the_block(here: Path) -> None:
    path = here / "m.json"
    path.write_text('{"ci": {"a": 1}, "full": {"b": 2}}', encoding="ascii")
    assert full_run.load_full(path) == {"b": 2}
    assert full_run.load_file(path) == {"ci": {"a": 1}, "full": {"b": 2}}


def test_load_errors_are_clean(here: Path) -> None:
    path = here / "m.json"
    unreadable = "^" + re.escape("m.json is not readable: ")
    with pytest.raises(measured.MeasuredError, match=unreadable + "FileNotFound"):
        full_run.load_file(path)
    path.write_text("{not json", encoding="ascii")
    with pytest.raises(measured.MeasuredError, match=unreadable + "JSONDecodeError"):
        full_run.load_file(path)
    path.write_bytes(b'{"a": "\xff"}')
    with pytest.raises(measured.MeasuredError, match=unreadable + "UnicodeDecodeError"):
        full_run.load_file(path)
    path.write_text("[1]", encoding="ascii")
    text = "m.json is not a measured.json file"
    with pytest.raises(measured.MeasuredError, match="^" + re.escape(text) + "$"):
        full_run.load_file(path)
    text = "m.json has no full block. Run bridgeplan reproduce --write."
    for raw in ('{"ci": {}}', '{"full": 3}'):
        path.write_text(raw, encoding="ascii")
        with pytest.raises(measured.MeasuredError, match="^" + re.escape(text) + "$"):
            full_run.load_full(path)


def test_write_full_keeps_the_ci_block_and_leaves_no_part_file(here: Path) -> None:
    path = here / "m.json"
    path.write_text('{"schema": 1, "ci": {"a": 1}, "full": {"old": 0}}', "ascii")
    full_run.write_full(path, {"b": 2.5})
    assert json.loads(path.read_text(encoding="ascii")) == {
        "schema": 1,
        "ci": {"a": 1},
        "full": {"b": 2.5},
    }
    assert path.read_text(encoding="ascii") == measured.dump(
        {"schema": 1, "ci": {"a": 1}, "full": {"b": 2.5}}
    )
    assert [p.name for p in here.iterdir()] == ["m.json"]


def test_write_full_refuses_links_and_keeps_the_file(here: Path) -> None:
    real = here / "real.json"
    real.write_text('{"ci": {}}', encoding="ascii")
    link = here / "m.json"
    link.symlink_to(real)
    text = "m.json is a symbolic link. Choose a normal file path."
    with pytest.raises(measured.MeasuredError, match="^" + re.escape(text)):
        full_run.write_full(link, {"b": 2})
    part = here / "real.json.part"
    part.symlink_to(here / "elsewhere")
    text = "real.json.part is a symbolic link. Remove it."
    with pytest.raises(measured.MeasuredError, match="^" + re.escape(text)):
        full_run.write_full(real, {"b": 2})
    assert real.read_text(encoding="ascii") == '{"ci": {}}'
    assert not (here / "elsewhere").exists()
