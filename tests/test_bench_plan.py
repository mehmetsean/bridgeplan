import argparse
import csv
import hashlib
import importlib.util
import math
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from bridgeplan import columnar, fetch, measured, panel, plan_inputs
from bridgeplan.markov import FIXED_500
from bridgeplan.types import Panel
from outputs_helpers import SMALL, tiny_panel
from test_cli import make_zips, pass_gate

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def load() -> ModuleType:
    path = ROOT / "benchmarks" / "bench_plan.py"
    spec = importlib.util.spec_from_file_location("bench_plan", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_plan"] = module
    spec.loader.exec_module(module)
    return module


bench = load()


def method(name: str, seconds: float, objective: float) -> Any:
    return bench.Method(name, seconds, objective, objective / 100.0, 0.25)


def hand_run(**kw: Any) -> Any:
    methods = (
        method("worst_first", 0.5, 60.0),
        method("worst_first_menu", 0.25, 80.0),
        method("greedy_ratio", 0.125, 90.0),
        method("milp", 2.0, 100.0),
    )
    values: dict[str, Any] = {
        "label": "x",
        "bridges": 3,
        "level": 0.5,
        "yearly_budget": 100.0,
        "largest_cost": 250.0,
        "options_before": 60,
        "options_after": 20,
        "build_seconds": 0.5,
        "lp_seconds": 0.25,
        "lp_bound": 101.0,
        "fractional": 2,
        "status": "optimal",
        "milp_seconds": 2.0,
        "gap": 0.0,
        "step": "milp_optimal",
        "heuristic": False,
        "dual_bound": 100.0,
        "tolerance": 0.0,
        "poor_do_nothing": 0.5,
        "methods": methods,
    }
    values.update(kw)
    return bench.Run(**values)


def test_format_run_prints_every_field_from_hand_values() -> None:
    lines = bench.format_run(hand_run())
    assert lines[:5] == [
        "x, level 0.5: 3 bridges, yearly budget 100,"
        " largest option 250 (2.5 of a year)",
        "  options 60 before pruning, 20 after; build 0.500 s",
        "  LP 0.250 s, bound 101, fractional bridges F 2",
        "  MILP status optimal, 2.000 s (includes the LP), gap 0,"
        " step milp_optimal, heuristic no",
        "  poor deck area share in year 10 without work: 0.5000",
    ]
    assert lines[6] == (
        "  worst_first         0.500           60         0.6000           0.2500"
    )
    assert lines[9] == (
        "  milp                2.000          100         1.0000           0.2500"
    )
    assert len(lines) == 10


def test_an_open_gap_and_a_heuristic_run_print_as_such() -> None:
    run = hand_run(gap=math.inf, heuristic=True, status="time_limit")
    text = "\n".join(bench.format_run(run))
    assert "gap open" in text
    assert "heuristic yes" in text
    assert "status time_limit" in text


def test_a_method_share_with_no_benefit_prints_n_a() -> None:
    none = (*hand_run().methods[:3], bench.Method("milp", 2.0, 0.0, math.nan, 0.25))
    lines = bench.format_run(hand_run(methods=none))
    assert lines[9] == (
        "  milp                2.000            0            n/a           0.2500"
    )


def test_a_zero_budget_prints_without_dividing() -> None:
    first = bench.format_run(hand_run(yearly_budget=0.0))[0]
    assert "(n/a of a year)" in first


def test_check_run_accepts_a_consistent_run() -> None:
    assert bench.check_run(hand_run()) == []


def test_check_run_flags_a_bound_below_a_baseline() -> None:
    problems = bench.check_run(hand_run(dual_bound=89.0))
    assert problems == ["x level 0.5: bound below greedy_ratio"]


def test_check_run_flags_a_finished_milp_below_a_baseline() -> None:
    bad = (*hand_run().methods[:3], method("milp", 2.0, 85.0))
    problems = bench.check_run(hand_run(methods=bad))
    assert problems == ["x level 0.5: MILP below greedy_ratio"]


def test_the_gap_lets_a_finished_milp_sit_just_below_a_baseline() -> None:
    bad = (*hand_run().methods[:3], method("milp", 2.0, 89.99))
    assert bench.check_run(hand_run(methods=bad, tolerance=1e-3)) == []
    assert bench.check_run(hand_run(methods=bad, tolerance=1e-5)) != []


def test_a_time_limit_run_is_judged_by_its_bound_only() -> None:
    low = (*hand_run().methods[:3], method("milp", 2.0, 70.0))
    run = hand_run(methods=low, status="time_limit", dual_bound=95.0)
    assert bench.check_run(run) == []
    assert bench.check_run(replace(run, dual_bound=85.0)) != []


def test_median_run_takes_the_middle_time_and_keeps_the_rest() -> None:
    def timed(a: float, b: float, c: float, d: float) -> Any:
        methods = (method("worst_first", d, 60.0), method("milp", d, 100.0))
        return hand_run(build_seconds=a, lp_seconds=b, milp_seconds=c, methods=methods)

    runs = [timed(1, 5, 9, 3), timed(3, 4, 7, 1), timed(2, 6, 8, 2)]
    out = bench.median_run(runs)
    assert (out.build_seconds, out.lp_seconds, out.milp_seconds) == (2, 5, 8)
    assert [m.seconds for m in out.methods] == [2, 2]
    assert out.methods[0].objective == 60.0
    assert out.status == "optimal"
    assert bench.median_run(runs[:1]) == runs[0]


def test_only_runs_below_5000_bridges_repeat() -> None:
    assert bench.repeats_for(4999) == 3
    assert bench.repeats_for(5000) == 1
    assert bench.repeats_for(10, 5) == 5


def test_percents_follow_the_flags() -> None:
    parse = bench.build_parser().parse_args
    assert bench.percents(parse([])) == [0.1, 1.0, 5.0]
    assert bench.percents(parse(["--ten-percent"])) == [0.1, 1.0, 5.0, 10.0]
    assert bench.percents(parse(["--samples", "2", "3"])) == [2.0, 3.0]
    assert bench.percents(parse(["--quick", "--ten-percent"])) == [0.02]


def test_the_limits_of_repeats_and_samples_are_inclusive() -> None:
    parse = bench.build_parser().parse_args
    assert bench.check_args(parse(["--repeats", "1"])) is None
    assert bench.check_args(parse(["--repeats", "25"])) is None
    assert bench.check_args(parse(["--samples", "100"])) is None
    assert bench.check_args(parse(["--repeats", "0"])) is not None
    assert bench.check_args(parse(["--repeats", "26"])) is not None
    assert bench.check_args(parse(["--samples", "100.0001"])) is not None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("0", "must be above 0 and finite: '0'"),
        ("-1", "must be above 0 and finite: '-1'"),
        ("inf", "must be above 0 and finite: 'inf'"),
        ("nan", "must be above 0 and finite: 'nan'"),
        ("abc", "not a number: 'abc'"),
    ],
)
def test_numbers_must_be_above_zero_and_finite(text: str, message: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=f"^{re.escape(message)}$"):
        bench.positive(text)
    assert bench.positive("0.5") == 0.5


def independent_in_sample(state: str, structure: str, rate: float) -> bool:
    digest = hashlib.blake2b(f"{state}|{structure}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") < int(rate * 2**64)


def example_keys(rate: float) -> tuple[set[tuple[str, str]], int]:
    keys = set()
    rows = 0
    with (EXAMPLES / "panel_sample.csv").open(newline="", encoding="ascii") as f:
        for r in csv.DictReader(f):
            if independent_in_sample(r["state"], r["structure"], rate):
                keys.add((r["state"], r["structure"]))
                rows += 1
    return keys, rows


def test_restrict_keeps_exactly_the_bridges_inside_the_hash_rate() -> None:
    data = measured.read_examples(EXAMPLES)
    small = bench.restrict(data, 0.001)
    keys, rows = example_keys(0.001)
    assert {(k.state, k.structure) for k in small.keys} == keys
    assert 0 < len(keys) < data.n_bridges
    assert len(small) == rows
    assert small.sample == 0.001
    assert int(small.bridge.max()) + 1 == small.n_bridges
    half = bench.restrict(data, 0.0005)
    assert {(k.state, k.structure) for k in half.keys} < keys


def test_restrict_returns_the_panel_at_or_above_its_own_rate() -> None:
    data = measured.read_examples(EXAMPLES)
    assert bench.restrict(data, 0.0025) is data
    assert bench.restrict(data, 0.5) is data


def test_sample_panel_skips_what_the_examples_cannot_hold() -> None:
    assert bench.sample_panel(1.0, None, EXAMPLES) is None
    got = bench.sample_panel(0.1, None, EXAMPLES)
    assert got is not None
    assert got.n_bridges == len(example_keys(0.001)[0])


@pytest.fixture(scope="module")
def case() -> Any:
    data = tiny_panel(150)
    return bench.prepare(data, SMALL, FIXED_500)


def test_prepare_fits_the_portfolio_of_the_last_file(case: Any) -> None:
    assert case.start_year == 2026
    assert case.bridges_in_file == 150
    assert 0 < len(case.table) == len(case.keys) <= 150


def test_owner_case_takes_the_smallest_key_hashes(case: Any) -> None:
    owner = bench.owner_case(case, 5)
    hashes = sorted(panel.key_hash(k.state, k.structure) for k in case.keys)
    got = sorted(panel.key_hash(k.state, k.structure) for k in owner.keys)
    assert got == hashes[:5]
    assert len(owner.table) == 5
    assert owner.table.rating.tolist() == [
        int(case.table.rating[case.keys.index(k)]) for k in owner.keys
    ]
    assert len(bench.owner_case(case, 10_000).table) == len(case.table)


def test_one_run_matches_the_pipeline_and_the_checks_hold(case: Any) -> None:
    costs = plan_inputs.load_unit_costs()
    run = bench.one_run(case, "tiny", 1.0, SMALL, costs)
    assert run.bridges == len(case.table)
    assert run.status == "optimal"
    assert run.options_after <= run.options_before
    assert [m.name for m in run.methods] == [
        "worst_first",
        "worst_first_menu",
        "greedy_ratio",
        "milp",
    ]
    assert run.method("milp").share == 1.0
    assert all(m.share <= 1.0 + 1e-9 for m in run.methods)
    assert all(0.0 <= m.poor_year10 <= run.poor_do_nothing for m in run.methods)
    assert bench.check_run(run) == []
    assert run.dual_bound >= run.method("milp").objective


def test_a_run_with_no_benefit_has_a_nan_share(case: Any) -> None:
    flat = replace(case, table=replace(case.table, rating=case.table.rating * 0 + 9))
    run = bench.one_run(flat, "flat", 1.0, SMALL, plan_inputs.load_unit_costs())
    assert math.isnan(run.method("milp").share)


def test_quick_form_runs_and_prints_every_part(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert bench.main(["--quick", "--examples", str(EXAMPLES)]) == 0
    text = capsys.readouterr().out
    for part in (
        "machine: ",
        "python ",
        "numpy ",
        "highspy ",
        "options ",
        "before pruning",
        "fractional bridges F",
        "MILP status",
        "worst_first_menu",
        "greedy_ratio",
        "poor share y10",
        "owner case, level 0.5",
    ):
        assert part in text


def test_samples_above_the_examples_are_skipped_with_a_reason(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "prepare", lambda *a: _raise())
    assert bench.main(["--samples", "1", "5", "--examples", str(EXAMPLES)]) == 1
    cap = capsys.readouterr()
    assert "1 percent: skipped, it needs --raw" in cap.out
    assert "5 percent: skipped, it needs --raw" in cap.out
    assert "no sample could run" in cap.err


def _raise() -> None:
    raise AssertionError("must not run")


def test_a_raw_folder_runs_every_sample_through_the_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    monkeypatch.setattr(fetch, "load_sources", lambda path=None: pins)
    rates: list[float] = []

    def build(zips: object, sample: float, max_file_year: int | None = None) -> Panel:
        rates.append(sample)
        return tiny_panel(60)

    monkeypatch.setattr(columnar, "build_panel", build)
    argv = ["--raw", str(tmp_path), "--samples", "0.1", "1", "--levels", "1"]
    argv += ["--time-limit", "20", "--repeats", "1", "--no-owner"]
    assert bench.main(argv) == 0
    assert rates == [0.001, 0.01]
    text = capsys.readouterr().out
    assert "0.1 percent, level 1" in text
    assert "1 percent, level 1" in text
    assert "owner case" not in text
    assert "skipped" not in text


def test_a_missing_raw_folder_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.main(["--raw", str(tmp_path / "none")]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_missing_examples_are_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.main(["--quick", "--examples", str(tmp_path)]) == 1
    assert "is missing. Run from the repo folder or pass --examples." in (
        capsys.readouterr().err
    )


def test_a_failed_check_makes_the_exit_code_1(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "check_run", lambda run: ["planted problem"])
    assert bench.main(["--quick", "--no-owner", "--examples", str(EXAMPLES)]) == 1
    assert "check failed: planted problem" in capsys.readouterr().err


def test_bad_options_are_usage_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert bench.main(["--repeats", "0"]) == 2
    assert "--repeats must be from 1 to 25" in capsys.readouterr().err
    assert bench.main(["--repeats", "26"]) == 2
    assert "--repeats must be from 1 to 25" in capsys.readouterr().err
    assert bench.main(["--samples", "100.5"]) == 2
    assert "--samples must be at most 100" in capsys.readouterr().err
    assert bench.main(["--samples", "1", "1.0"]) == 2
    assert "--samples has a value twice" in capsys.readouterr().err
    assert bench.main(["--samples", "10", "--ten-percent"]) == 2
    assert "--samples has a value twice" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        bench.main(["--levels", "0"])
    assert e.value.code == 2
    assert "must be above 0 and finite: '0'" in capsys.readouterr().err


def test_a_sample_with_no_bridge_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["--samples", "0.00001", "--no-owner", "--examples", str(EXAMPLES)]
    assert bench.main(argv) == 2
    err = capsys.readouterr().err
    assert "bench_plan: the 1e-05 percent sample holds no bridges" in err


def test_a_run_with_no_lp_result_prints_n_a_not_zero() -> None:
    run = hand_run(lp_bound=math.nan, fractional=0)
    assert "  LP 0.250 s, bound n/a, fractional bridges F n/a" in bench.format_run(run)


def test_the_owner_case_uses_the_largest_sample_in_any_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes: list[int] = []
    real = bench.owner_case

    def spy(case: Any, count: int = 200) -> Any:
        sizes.append(case.bridges_in_file)
        return real(case, count)

    monkeypatch.setattr(bench, "owner_case", spy)
    base = ["--examples", str(EXAMPLES), "--levels", "1", "--repeats", "1"]
    base += ["--time-limit", "3"]
    assert bench.main(base + ["--samples", "0.25", "0.1"]) == 0
    assert bench.main(base + ["--samples", "0.1", "0.25"]) == 0
    assert sizes[0] == sizes[1]
    assert bench.main(base + ["--samples", "0.1"]) == 0
    assert sizes[2] < sizes[0]
