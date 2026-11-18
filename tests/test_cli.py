from pathlib import Path

import pytest

import bridgeplan
from bridgeplan import cli, fetch, nbi

COMMANDS = [
    ["build", "data/raw"],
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
