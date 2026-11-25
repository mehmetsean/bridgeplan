import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bridgeplan import cli, columnar, outputs, plan_run
from bridgeplan import panel as panel_module
from bridgeplan.assumptions import Assumptions, load_assumptions
from bridgeplan.markov import FIXED_500, EmControl
from bridgeplan.plan_inputs import UnitCosts
from bridgeplan.safe_text import shown
from bridgeplan.types import Counts, Panel
from outputs_helpers import hand_result, tiny_panel
from test_cli import make_zips, pass_gate

NAMES = ["README.txt", "analysis.html", "analysis.md", "metrics.csv", "plan.csv"]


def use_tiny_panel(monkeypatch: pytest.MonkeyPatch, calls: list[float]) -> None:
    data = tiny_panel()

    def build(zips: object, sample: float, max_file_year: int | None = None) -> Panel:
        calls.append(sample)
        return data

    def quick() -> Assumptions:
        return replace(load_assumptions(), time_limit=60.0, gap=0.0, min_cases=1)

    real = plan_run.run_analysis

    def fast(
        data: Panel,
        a: Assumptions,
        level: float,
        costs: UnitCosts,
        control: EmControl = FIXED_500,
    ) -> outputs.AnalysisResult:
        return real(data, a, level, costs, control)

    monkeypatch.setattr(columnar, "build_panel", build)
    monkeypatch.setattr(cli, "load_assumptions", quick)
    monkeypatch.setattr(plan_run, "run_analysis", fast)


def test_help_lists_exit_codes_and_files(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["plan", "--help"])
    out = capsys.readouterr().out
    assert "exit codes: 0 done, 1 error, 3" in out
    assert "metrics.csv, plan.csv, analysis.md, analysis.html" in out


def test_main_passes_plan_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, float, int, float, str]] = []

    def fake(raw: str, sample: float, seed: int, level: float, out: str) -> int:
        seen.append((raw, sample, seed, level, out))
        return 0

    monkeypatch.setattr(cli, "run_plan", fake)
    argv = ["plan", "--raw", "r", "--sample", "0.5", "--seed", "7"]
    assert cli.main([*argv, "--budget-level", "2", "--out", "o"]) == 0
    assert seen == [("r", 0.5, 7, 2.0, "o")]


def test_plan_writes_the_files_and_prints_a_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    calls: list[float] = []
    use_tiny_panel(monkeypatch, calls)
    out = tmp_path / "plan"
    assert cli.run_plan(str(tmp_path), 0.25, 5, 1.0, str(out), pins) == 0
    assert calls == [0.25]
    assert sorted(p.name for p in out.iterdir()) == NAMES
    text = capsys.readouterr().out
    assert "milp" in text
    assert "fractional bridges" in text
    assert f"wrote {shown(out)}" in text
    page = (out / "analysis.md").read_text(encoding="utf-8")
    assert "| plan\\_sample | 0.25 |" in page
    assert "| seed | 5 |" in page
    assert (out / "plan.csv").read_text(encoding="utf-8").count("\n") > 1


def test_plan_files_are_identical_for_one_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])
    real = plan_run.analyse

    def fixed_time(*args: Any, **kw: Any) -> outputs.AnalysisResult:
        found = real(*args, **kw)
        return replace(found, milp=replace(found.milp, seconds=1.0, lp_seconds=0.5))

    monkeypatch.setattr(plan_run, "analyse", fixed_time)
    for name in ("a", "b"):
        assert (
            cli.run_plan(str(tmp_path), 0.25, 5, 1.0, str(tmp_path / name), pins) == 0
        )
    for name in NAMES:
        one = (tmp_path / "a" / name).read_bytes()
        assert one == (tmp_path / "b" / name).read_bytes()


def test_plan_exit_3_when_a_year_was_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch, bad=(2021,))
    use_tiny_panel(monkeypatch, [])
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(tmp_path / "p"), pins) == 3
    assert "wrote" in capsys.readouterr().out


@pytest.mark.parametrize(
    "setup,expect",
    [
        ("missing", "does not exist. Run bridgeplan fetch first"),
        ("empty", "no year zips like 2024.zip"),
    ],
)
def test_plan_without_zips(
    setup: str, expect: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "raw"
    if setup == "empty":
        folder.mkdir()
    assert cli.run_plan(str(folder), 0.05, 1, 1.0, str(tmp_path / "p"), {}) == 1
    assert expect in capsys.readouterr().err


def test_plan_bad_sample_hash_and_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    out = str(tmp_path / "p")
    assert cli.run_plan(str(tmp_path), 2.0, 1, 1.0, out, pins) == 1
    assert "sample must be" in capsys.readouterr().err
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])
    assert cli.run_plan(str(tmp_path), 0.25, -1, 1.0, out, pins) == 1
    assert "seed must be a whole number from 0 to" in capsys.readouterr().err
    assert cli.run_plan(str(tmp_path), 0.25, 1, 0.0, out, pins) == 1
    assert "level must be above 0" in capsys.readouterr().err
    (tmp_path / "2020.zip").write_bytes(b"changed")
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, out, pins) == 1
    assert "sha256 mismatch" in capsys.readouterr().err
    assert not (tmp_path / "p").exists()


def test_plan_stops_when_every_year_fails_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch, bad=(2020, 2021))
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(tmp_path / "p"), pins) == 1
    assert "no year passed the layout gate" in capsys.readouterr().err


def test_plan_refuses_a_bad_output_folder_before_any_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    calls: list[float] = []
    use_tiny_panel(monkeypatch, calls)
    real = tmp_path / "real"
    real.mkdir()
    keep = tmp_path / "keep.txt"
    keep.write_text("safe", encoding="utf-8")
    (real / "plan.csv").symlink_to(keep)
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(real), pins) == 1
    assert "is a symbolic link" in capsys.readouterr().err
    assert calls == []
    assert keep.read_text(encoding="utf-8") == "safe"


def test_plan_empty_panel_is_a_clean_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])
    monkeypatch.setattr(
        columnar,
        "build_panel",
        lambda *a, **k: panel_module.empty_panel(1.0, None, Counts({})),
    )
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(tmp_path / "p"), pins) == 1
    assert "the panel has no inspections" in capsys.readouterr().err
    assert not (tmp_path / "p").exists()


def test_plan_disk_error_has_a_next_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])

    def broken(*args: object) -> None:
        raise OSError("disk full\x07")

    monkeypatch.setattr(outputs, "write_analysis", broken)
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(tmp_path / "p"), pins) == 1
    err = capsys.readouterr().err
    assert (
        "disk full\\u0007. Some files may have been written. Run bridgeplan plan" in err
    )


def test_a_long_raw_path_in_an_error_is_cut(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hostile = str(tmp_path / ("x\x07" + "y" * 200))
    assert cli.run_plan(hostile, 0.05, 1, 1.0, str(tmp_path / "p"), {}) == 1
    err = capsys.readouterr().err
    assert "\x07" not in err
    assert "..." in err


def test_plan_into_a_read_only_folder_is_a_clean_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])
    out = tmp_path / "ro"
    out.mkdir()
    out.chmod(0o500)
    try:
        assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(out), pins) == 1
    finally:
        out.chmod(0o700)
    assert "Run bridgeplan plan again" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_plan_catches_any_other_failure_with_a_short_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])
    for error in (MemoryError("big\x07"), KeyError("k‮")):

        def broken(*args: object, error: Exception = error) -> None:
            raise error

        monkeypatch.setattr(plan_run, "run_analysis", broken)
        out = str(tmp_path / "p")
        assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, out, pins) == 1
        err = capsys.readouterr().err
        assert f"bridgeplan plan: stopped by {type(error).__name__}: " in err
        assert "\x07" not in err
        assert "‮" not in err
        assert err.endswith(
            "Some files may have been written. Run bridgeplan plan again.\n"
        )
    assert not (tmp_path / "p").exists()


def test_a_failed_second_write_says_files_may_be_mixed_and_a_rerun_fixes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_tiny_panel(monkeypatch, [])
    out = tmp_path / "p"
    out.mkdir()
    (out / "README.txt").write_text("mine", encoding="utf-8")
    real = Path.write_text

    def flaky(self: Path, *args: Any, **kw: Any) -> int:
        if self.name == "plan.csv":
            raise OSError("disk full")
        return real(self, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", flaky)
        assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(out), pins) == 1
    err = capsys.readouterr().err
    assert (
        "disk full. Some files may have been written. Run bridgeplan plan again:"
        " it replaces the four files and keeps an existing README.txt." in err
    )
    assert (out / "metrics.csv").exists()
    assert not (out / "plan.csv").exists()
    (out / "metrics.csv").write_text("old", encoding="utf-8")
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, str(out), pins) == 0
    assert sorted(p.name for p in out.iterdir()) == NAMES
    assert (out / "metrics.csv").read_text(encoding="utf-8") != "old"
    assert (out / "README.txt").read_text(encoding="utf-8") == "mine"


def test_help_says_a_rerun_replaces_four_files_and_writes_are_not_atomic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["plan", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "A rerun replaces the four files and keeps an existing README.txt." in out
    assert "some may be new and some old, so run plan again" in out


def test_an_unknown_command_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Parser:
        def parse_args(self, argv: object) -> argparse.Namespace:
            return argparse.Namespace(command="x\x07y")

    monkeypatch.setattr(cli, "build_parser", lambda: Parser())
    assert cli.main([]) == 2
    assert capsys.readouterr().err == "bridgeplan: unknown command x\\u0007y\n"


def test_a_linked_parent_of_the_output_folder_is_followed(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    outputs.check_folder(tmp_path / "link" / "plan")
    outputs.write_analysis(tmp_path / "link" / "plan", hand_result())
    assert sorted(p.name for p in (real / "plan").iterdir()) == NAMES
