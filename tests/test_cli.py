import hashlib
from pathlib import Path

import pytest

import bridgeplan
from bridgeplan import cache, cli, columnar, fetch, nbi
from nbi_fixtures import bridge_line, write_zip
from panel_same import assert_same_panel

COMMANDS = [
    ["evaluate", "data/raw"],
    ["plan", "data/panel.npz"],
    ["reproduce"],
    ["reproduce", "--quick"],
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
