import csv
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import bridgeplan
from bridgeplan import cache, cli, columnar, evaluate, fetch, measured, nbi, panel
from bridgeplan.markov import EmControl
from nbi_fixtures import bridge_line, write_zip
from panel_same import assert_same_panel

COMMANDS = [
    ["plan", "data/panel.npz"],
]


def test_version() -> None:
    assert bridgeplan.__version__


@pytest.mark.parametrize("argv", COMMANDS)
def test_stub_exits_2_with_message(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "not built yet" in out.err
    assert argv[0] in out.err


def test_no_command_is_an_error() -> None:
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 2


def test_defaults() -> None:
    args = cli.build_parser().parse_args(["plan", "p.npz"])
    assert args.budget_level == 1.0
    assert args.plan_sample == 0.05


def report(year: int, reasons: tuple[str, ...] = ()) -> nbi.YearReport:
    return nbi.YearReport(year, 10, 445, 445, 0, 5, (), (), reasons)


def test_fetch_downloads_and_runs_the_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def fake_fetch(years: list[int], out: Path) -> list[fetch.FetchedFile]:
        seen["years"] = years
        seen["out"] = out
        return [fetch.FetchedFile(y, Path(f"{y}.zip"), "ab" * 32, 99) for y in years]

    def fake_gate(year: int, path: Path) -> nbi.YearReport:
        return report(year, ("bad",) if year == 2001 else ())

    monkeypatch.setattr(fetch, "fetch", fake_fetch)
    monkeypatch.setattr(fetch, "gate_file", fake_gate)
    assert cli.main(["fetch", "--years", "2000-2001", "--out", "data/raw"]) == 3
    assert seen == {"years": [2000, 2001], "out": Path("data/raw")}
    out = capsys.readouterr().out
    assert "2000 " + "ab" * 32 in out
    assert "2001: bad" in out
    assert "dropped 1 year" in out


def test_fetch_error_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_fetch(years: list[int], out: Path) -> list[fetch.FetchedFile]:
        raise fetch.HashMismatch(2001, "a" * 64, "b" * 64)

    monkeypatch.setattr(fetch, "fetch", fake_fetch)
    assert cli.main(["fetch", "--years", "2001"]) == 1
    err = capsys.readouterr().err
    assert "b" * 64 in err


def test_fetch_bad_years_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["fetch", "--years", "1999"]) == 1
    assert "years must be" in capsys.readouterr().err


def test_fetch_exit_0_when_every_year_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        fetch,
        "fetch",
        lambda years, out: [fetch.FetchedFile(y, Path("x"), "00", 1) for y in years],
    )
    monkeypatch.setattr(fetch, "gate_file", lambda year, path: report(year))
    assert cli.main(["fetch", "--years", "2000"]) == 0
    assert "all 1 years passed" in capsys.readouterr().out


def test_fetch_help_lists_the_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["fetch", "--help"])
    out = capsys.readouterr().out
    assert "exit codes" in out
    assert "3 the layout gate dropped" in out
    assert "2003,2005" in out


def test_fetch_accepts_an_absolute_out_under_a_symlinked_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(link)
    monkeypatch.setenv("PWD", str(link))
    seen: list[Path] = []

    def fake_open(url: str) -> object:
        raise fetch.FetchError("stop")

    original = fetch.safe_out_dir

    def spy(out: Path, base: Path) -> Path:
        folder = original(out, base)
        seen.append(folder)
        return folder

    monkeypatch.setattr(fetch, "safe_out_dir", spy)
    monkeypatch.setattr(fetch, "open_url", fake_open)
    assert cli.main(["fetch", "--years", "2000", "--out", f"{link}/sub2"]) == 1
    assert seen == [(real / "sub2").resolve()]


def pass_gate(monkeypatch: pytest.MonkeyPatch, bad: tuple[int, ...] = ()) -> None:
    monkeypatch.setattr(
        fetch,
        "gate_file",
        lambda year, path: report(year, ("bad",) if year in bad else ()),
    )


def make_zips(folder: Path) -> dict[int, fetch.Source]:
    write_zip(folder / "2020.zip", [bridge_line("1", "0618"), bridge_line("2", "0618")])
    write_zip(folder / "2021.zip", [bridge_line("1", "0620", "4")])
    write_zip(folder / "2030.zip", [bridge_line("1", "0620", "4")])
    pins = {}
    for y in (2020, 2021):
        digest = hashlib.sha256((folder / f"{y}.zip").read_bytes()).hexdigest()
        pins[y] = fetch.Source(
            y, "https://www.fhwa.dot.gov/x.zip", digest, 1, 1, 445, 1
        )
    return pins


def test_build_writes_the_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    monkeypatch.setattr(fetch, "load_sources", lambda path=None: pins)
    out = tmp_path / "panel.npz"
    argv = ["build", str(tmp_path), "--sample", "1.0", "--out", str(out)]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert "sample 1.0, 2 years, rows 3, bridges 2" in text
    assert f"wrote {out}" in text
    hashes = {y: p.sha256 for y, p in pins.items()}
    loaded = cache.load_panel(out, hashes, 1.0)
    raw = {y: tmp_path / f"{y}.zip" for y in pins}
    assert_same_panel(loaded, columnar.build_panel(raw, 1.0))


def test_build_defaults() -> None:
    args = cli.build_parser().parse_args(["build", "data/raw"])
    assert args.sample == 0.10
    assert args.out == "data/panel.npz"


@pytest.mark.parametrize(
    "setup,expect",
    [
        ("missing", "does not exist. Run bridgeplan fetch first"),
        ("empty", "no year zips like 2024.zip"),
    ],
)
def test_build_without_zips(
    setup: str, expect: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "raw"
    if setup == "empty":
        folder.mkdir()
    assert cli.run_build(str(folder), 0.1, str(tmp_path / "p.npz"), {}) == 1
    assert expect in capsys.readouterr().err


def test_build_bad_sample(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pins = make_zips(tmp_path)
    assert cli.run_build(str(tmp_path), 2.0, str(tmp_path / "p.npz"), pins) == 1
    assert "sample must be" in capsys.readouterr().err


def test_build_unpinned_year(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(tmp_path)
    del pins[2021]
    assert cli.run_build(str(tmp_path), 1.0, str(tmp_path / "p.npz"), pins) == 1
    assert "no pinned source for 2021" in capsys.readouterr().err


def test_build_hash_mismatch_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(tmp_path)
    (tmp_path / "2020.zip").write_bytes(b"changed")
    out = tmp_path / "p.npz"
    assert cli.run_build(str(tmp_path), 1.0, str(out), pins) == 1
    assert "sha256 mismatch" in capsys.readouterr().err
    assert not out.exists()


def test_build_refuses_to_overwrite_an_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(tmp_path)
    before = (tmp_path / "2020.zip").read_bytes()
    assert cli.run_build(str(tmp_path), 1.0, str(tmp_path / "2020.zip"), pins) == 1
    assert "is an input file" in capsys.readouterr().err
    assert (tmp_path / "2020.zip").read_bytes() == before


def test_build_refuses_a_symlink(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(tmp_path)
    (tmp_path / "real.npz").write_bytes(b"keep")
    (tmp_path / "link.npz").symlink_to(tmp_path / "real.npz")
    assert cli.run_build(str(tmp_path), 1.0, str(tmp_path / "link.npz"), pins) == 1
    assert "symbolic link" in capsys.readouterr().err
    assert (tmp_path / "real.npz").read_bytes() == b"keep"


def test_build_missing_out_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(tmp_path)
    assert cli.run_build(str(tmp_path), 1.0, str(tmp_path / "no" / "p.npz"), pins) == 1
    assert "Create it" in capsys.readouterr().err


def test_build_disk_error_has_a_next_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)

    def broken(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cache, "save_panel", broken)
    assert cli.run_build(str(tmp_path), 1.0, str(tmp_path / "p.npz"), pins) == 1
    err = capsys.readouterr().err
    assert "disk full" in err
    assert "Run bridgeplan build again" in err


def test_build_skips_a_year_that_fails_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch, bad=(2021,))
    out = tmp_path / "p.npz"
    assert cli.run_build(str(tmp_path), 1.0, str(out), pins) == 3
    text = capsys.readouterr().out
    assert "dropped 1 year" in text
    assert "sample 1.0, 1 years, rows 2" in text
    loaded = cache.load_panel(out, {2020: pins[2020].sha256})
    assert len(loaded) == 2


def test_build_stops_when_every_year_fails_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch, bad=(2020, 2021))
    out = tmp_path / "p.npz"
    assert cli.run_build(str(tmp_path), 1.0, str(out), pins) == 1
    assert "no year passed the layout gate" in capsys.readouterr().err
    assert not out.exists()


def test_reproduce_without_quick_is_not_built(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["reproduce"]) == 2
    assert "not built yet" in capsys.readouterr().err


def test_reproduce_quick_passes_when_the_block_matches(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    block = {"schema": 1, "settings": {}, "panel": {"a": 1}}
    monkeypatch.setattr(measured, "load_packaged", lambda path=None: block)
    monkeypatch.setattr(measured, "ci_block", lambda folder: dict(block))
    assert cli.main(["reproduce", "--quick"]) == 0
    assert "matches" in capsys.readouterr().out


def test_reproduce_quick_lists_differences(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    old = {"schema": 1, "settings": {}, "panel": {"a": 1, "b": 2}}
    new = {"schema": 1, "settings": {}, "panel": {"a": 5, "b": 6}}
    monkeypatch.setattr(measured, "load_packaged", lambda path=None: old)
    monkeypatch.setattr(measured, "ci_block", lambda folder: new)
    assert cli.main(["reproduce", "--quick"]) == 1
    err = capsys.readouterr().err
    assert "/panel/a is 5, expected 1" in err
    assert "2 values differ" in err


def test_reproduce_quick_without_examples_says_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["reproduce", "--quick", "--examples", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "is missing" in err
    assert "--examples" in err


def test_reproduce_quick_reports_an_unreadable_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(path: Path | None = None) -> dict[str, object]:
        raise measured.MeasuredError("measured.json is not readable")

    monkeypatch.setattr(measured, "load_packaged", broken)
    assert cli.main(["reproduce", "--quick"]) == 1
    assert "not readable" in capsys.readouterr().err


def test_evaluate_defaults_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli.build_parser().parse_args(["evaluate", "data/raw"])
    assert (args.sample, args.out) == (0.10, "eval/")
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--help"])
    assert "results.json" in capsys.readouterr().out


@pytest.mark.parametrize(
    "setup,expect",
    [
        ("missing", "does not exist. Run bridgeplan fetch first"),
        ("empty", "no year zips like 2024.zip"),
    ],
)
def test_evaluate_without_zips(
    setup: str, expect: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "raw"
    if setup == "empty":
        folder.mkdir()
    assert cli.run_evaluate(str(folder), 0.1, str(tmp_path / "eval"), {}) == 1
    assert expect in capsys.readouterr().err


def test_evaluate_bad_sample_and_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(tmp_path)
    assert cli.run_evaluate(str(tmp_path), 2.0, str(tmp_path / "e"), pins) == 1
    assert "sample must be" in capsys.readouterr().err
    (tmp_path / "2020.zip").write_bytes(b"changed")
    assert cli.run_evaluate(str(tmp_path), 1.0, str(tmp_path / "e"), pins) == 1
    assert "sha256 mismatch" in capsys.readouterr().err
    assert not (tmp_path / "e").exists()


def test_evaluate_stops_when_every_year_fails_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch, bad=(2020, 2021))
    assert cli.run_evaluate(str(tmp_path), 1.0, str(tmp_path / "e"), pins) == 1
    assert "no year passed the layout gate" in capsys.readouterr().err


def test_evaluate_needs_the_last_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    out = tmp_path / "e"
    assert cli.run_evaluate(str(tmp_path), 1.0, str(out), pins) == 1
    err = capsys.readouterr().err
    assert "no inspections in 2025" in err
    assert "bridgeplan fetch" in err
    assert not out.exists()


SMALL = measured.Settings(
    kappas=(0.0,),
    control=EmControl(tol=None, max_steps=10),
    draws=20,
    origins=(2022,),
    multi_origins=(2016,),
)


def use_examples(
    monkeypatch: pytest.MonkeyPatch,
    settings: measured.Settings = SMALL,
    calls: list[int | None] | None = None,
) -> None:
    data = measured.read_examples(Path(__file__).resolve().parent.parent / "examples")

    def build(zips: Any, sample: float, max_file_year: int | None = None) -> Any:
        if calls is not None:
            calls.append(max_file_year)
        if max_file_year is None:
            return data
        return panel.restrict_dates(data, max_file_year)

    monkeypatch.setattr(columnar, "build_panel", build)
    monkeypatch.setattr(measured, "FULL_SETTINGS", settings)


def test_compute_uses_the_early_panel_it_is_given() -> None:
    folder = Path(__file__).resolve().parent.parent / "examples"
    data = measured.read_examples(folder)
    plain = measured.compute(data, SMALL)
    early = panel.restrict_dates(data, 2016)
    recent = (early.year >= 2015).nonzero()[0]
    rating = early.rating.copy()
    rating[recent] = 9
    changed = dataclasses.replace(early, rating=rating)
    got = measured.compute(
        data, SMALL, {2016: changed, 2022: panel.restrict_dates(data, 2022)}
    )
    last: dict[tuple[str, str], int] = {}
    with (folder / "panel_sample.csv").open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            year = int(row["year"])
            if year <= 2016:
                last[(row["state"], row["structure"])] = max(
                    year, last.get((row["state"], row["structure"]), 0)
                )
    expected = sum(1 for y in last.values() if y >= 2015)
    assert expected > 0
    assert got["chain"]["multistep"]["2016"]["n_starts"] == expected
    assert plain["chain"]["multistep"]["2016"]["n_starts"] != expected


def test_evaluate_writes_results_and_prints_a_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    calls: list[int | None] = []
    use_examples(monkeypatch, calls=calls)
    out = tmp_path / "new" / "eval"
    assert cli.run_evaluate(str(tmp_path), 0.0025, str(out), pins) == 0
    assert calls == [None, 2016, 2022]
    text = capsys.readouterr().out
    assert "window 2023 to 2025" in text
    assert "cohort minus persistence, log loss" in text
    assert "cohort minus empirical, log loss" in text
    assert "multi-step origin 2016" in text
    assert f"wrote {out / 'results.json'}" in text
    data = json.loads((out / "results.json").read_text(encoding="ascii"))
    assert data["inputs"]["years"] == [2020, 2021]
    assert data["inputs"]["sha256"]["2020"] == pins[2020].sha256
    assert data["settings"]["draws"] == 20


def test_evaluate_exit_3_when_a_year_was_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch, bad=(2021,))
    use_examples(monkeypatch)
    assert cli.run_evaluate(str(tmp_path), 0.0025, str(tmp_path / "e"), pins) == 3
    assert "dropped 1 year" in capsys.readouterr().out


def test_evaluate_disk_error_has_a_next_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_examples(monkeypatch)
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="ascii")
    assert cli.run_evaluate(str(tmp_path), 0.0025, str(blocker / "e"), pins) == 1
    assert "Run bridgeplan evaluate again" in capsys.readouterr().err


def test_main_passes_evaluate_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, float, str]] = []

    def fake(raw: str, sample: float, out: str) -> int:
        seen.append((raw, sample, out))
        return 0

    monkeypatch.setattr(cli, "run_evaluate", fake)
    assert cli.main(["evaluate", "raw", "--sample", "0.5", "--out", "o"]) == 0
    assert seen == [("raw", 0.5, "o")]


def small_block(brier: float | None) -> dict[str, Any]:
    ll = {"estimate": 0.1, "lower": 0.0, "upper": 0.2}
    main = {"n": 5, "log_loss": 1.0, "rps": 0.1, "accuracy": 0.5}
    models = {name: {"main": main} for name in evaluate.MODEL_NAMES}
    counts = {"n_test": 5, "n_work": 1, "work_share": 0.2}
    vs = {b: {"cohort": {"log_loss": ll}} for b in evaluate.BASELINES}
    return {
        "settings": {"origins": [2022]},
        "baselines": {"windows": {"2022": {"models": models, "counts": counts}}},
        "chain": {
            "windows": {"2022": {"models": {}, "bootstrap": {"vs": vs}}},
            "multistep": {
                "2016": {"rows": {"all": {"n": 0, "n_poor": 0, "brier": brier}}}
            },
        },
    }


def test_summary_prints_na_for_an_empty_multistep_row() -> None:
    lines = cli.summary_lines(small_block(None))
    assert lines[-1] == "multi-step origin 2016: n 0, poor 0, brier n/a"


def test_summary_prints_the_brier_score_when_present() -> None:
    lines = cli.summary_lines(small_block(0.12345))
    assert lines[-1].endswith("brier 0.1235")


def test_evaluate_refuses_a_symlinked_results_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_examples(monkeypatch)
    out = tmp_path / "e"
    out.mkdir()
    keep = tmp_path / "keep.txt"
    keep.write_text("safe", encoding="ascii")
    (out / "results.json").symlink_to(keep)
    assert cli.run_evaluate(str(tmp_path), 0.0025, str(out), pins) == 1
    assert "symbolic link" in capsys.readouterr().err
    assert keep.read_text(encoding="ascii") == "safe"


def test_evaluate_refuses_a_folder_as_the_results_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    use_examples(monkeypatch)
    out = tmp_path / "e"
    (out / "results.json").mkdir(parents=True)
    assert cli.run_evaluate(str(tmp_path), 0.0025, str(out), pins) == 1
    assert "not a regular file" in capsys.readouterr().err
