import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bridgeplan import cli, fetch, full_run, measured
from nbi_fixtures import bridge_line, write_zip
from test_cli import make_zips, pass_gate
from test_full_run import builder, fake_clock, small_settings

YEARS = range(2000, 2026)


def all_zips(folder: Path) -> dict[int, fetch.Source]:
    pins = {}
    for y in YEARS:
        path = folder / f"{y}.zip"
        write_zip(path, [bridge_line(str(y), "0618")])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pins[y] = fetch.Source(
            y, "https://www.fhwa.dot.gov/x.zip", digest, 1, 1, 445, 1
        )
    return pins


@pytest.fixture(scope="module")
def real_block(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    folder = tmp_path_factory.mktemp("raw")
    (folder / "2020.zip").write_bytes(b"abc")
    return full_run.compute(
        {2020: folder / "2020.zip"},
        {2020: "aa"},
        small_settings((1.0,)),
        builder([]),
        fake_clock(),
    )


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "raw"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)
    return folder


def use_block(
    monkeypatch: pytest.MonkeyPatch, block: dict[str, Any], seen: list[Any]
) -> None:
    def fake(zips: Any, hashes: Any, settings: Any, **more: Any) -> dict[str, Any]:
        seen.append((dict(zips), dict(hashes), settings, sorted(more)))
        return copy.deepcopy(block)

    monkeypatch.setattr(full_run, "compute", fake)


def stored(block: dict[str, Any] | None) -> Path:
    data: dict[str, Any] = {"schema": 1, "ci": {"panel": {"rows": 3}}}
    if block is not None:
        data["full"] = block
    path = Path("m.json")
    path.write_text(measured.dump(data), encoding="ascii")
    return path


def test_main_passes_reproduce_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, bool]] = []

    def fake(raw: str, write: bool) -> int:
        seen.append((raw, write))
        return 0

    monkeypatch.setattr(cli, "run_full", fake)
    assert cli.main(["reproduce"]) == 0
    assert cli.main(["reproduce", "--raw", "r", "--write"]) == 0
    assert seen == [("data/raw", False), ("r", True)]


@pytest.mark.parametrize("extra", [["--raw", "r"], ["--write"]])
def test_quick_with_a_full_run_flag_is_a_usage_error(
    extra: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def never(folder: Path) -> dict[str, Any]:
        raise AssertionError("the quick run must not start")

    monkeypatch.setattr(measured, "ci_block", never)
    assert cli.main(["reproduce", "--quick", *extra]) == 2
    assert capsys.readouterr().err == (
        "bridgeplan reproduce: --quick reads examples only."
        " Leave out --raw and --write, or leave out --quick.\n"
    )


def test_examples_without_quick_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(raw: str, write: bool) -> int:
        raise AssertionError("the full run must not start")

    monkeypatch.setattr(cli, "run_full", never)
    assert cli.main(["reproduce", "--examples", "e"]) == 2
    assert capsys.readouterr().err == (
        "bridgeplan reproduce: --examples is for --quick only."
        " Leave it out, or add --quick.\n"
    )


def test_help_names_the_full_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["reproduce", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "--write stores it instead" in out
    assert "are usage errors (exit 2)" in out
    assert "not built yet" not in out


def test_progress_goes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    cli.progress("building the panels")
    got = capsys.readouterr()
    assert (got.out, got.err) == ("", "bridgeplan reproduce: building the panels\n")


def test_full_run_writes_the_block_and_keeps_the_ci_block(
    raw: Path,
    real_block: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = all_zips(raw)
    pass_gate(monkeypatch)
    seen: list[Any] = []
    use_block(monkeypatch, real_block, seen)
    path = stored(None)
    assert cli.run_full("raw", True, pins, path) == 0
    data = json.loads(path.read_text(encoding="ascii"))
    assert data == {"schema": 1, "ci": {"panel": {"rows": 3}}, "full": real_block}
    zips, hashes, settings, more = seen[0]
    assert sorted(zips) == list(YEARS)
    assert hashes == {y: pins[y].sha256 for y in YEARS}
    assert settings is None
    assert more == ["note", "started"]
    out = capsys.readouterr().out
    assert "window 2023 to 2025" in out
    assert f"plan: {real_block['plan']['bridges']} bridges from 2026" in out
    assert out.endswith("wrote the full block to m.json\n")


def test_full_run_check_passes_on_the_same_block(
    raw: Path,
    real_block: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = all_zips(raw)
    pass_gate(monkeypatch)
    use_block(monkeypatch, real_block, [])
    path = stored(real_block)
    before = path.read_bytes()
    assert cli.run_full("raw", False, pins, path) == 0
    assert capsys.readouterr().out.endswith("measured.json matches the full run\n")
    assert path.read_bytes() == before


def test_full_run_check_lists_differences(
    raw: Path,
    real_block: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = all_zips(raw)
    pass_gate(monkeypatch)
    use_block(monkeypatch, real_block, [])
    old = copy.deepcopy(real_block)
    rows = old["panel"]["rows"]
    old["panel"]["rows"] = rows + 1
    old["inputs"]["zip_bytes"] = 4
    path = stored(old)
    assert cli.run_full("raw", False, pins, path) == 1
    got = capsys.readouterr()
    assert f"/panel/rows is {rows}, expected {rows + 1}\n" in got.err
    assert "/inputs/zip_bytes is 3, expected 4\n" in got.err
    assert got.err.endswith("2 values differ from measured.json\n")
    assert "matches" not in got.out


def test_full_run_check_needs_a_stored_block_before_any_work(
    raw: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = all_zips(raw)
    seen: list[Any] = []
    use_block(monkeypatch, {}, seen)
    path = stored(None)
    assert cli.run_full("raw", False, pins, path) == 1
    assert capsys.readouterr().err == (
        "bridgeplan reproduce: m.json has no full block."
        " Run bridgeplan reproduce --write.\n"
    )
    assert seen == []


def test_full_run_write_needs_a_readable_file_before_any_work(
    raw: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = all_zips(raw)
    seen: list[Any] = []
    use_block(monkeypatch, {}, seen)
    assert cli.run_full("raw", True, pins, Path("none.json")) == 1
    assert capsys.readouterr().err.startswith(
        "bridgeplan reproduce: none.json is not readable: "
    )
    assert seen == []


def test_full_run_needs_every_year(
    raw: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = make_zips(raw)
    seen: list[Any] = []
    use_block(monkeypatch, {}, seen)
    path = stored({})
    assert cli.run_full("raw", False, pins, path) == 1
    assert capsys.readouterr().err == (
        "bridgeplan reproduce: 24 year zips are missing in raw, the first is 2000."
        " Run bridgeplan fetch for 2000 to 2025 first.\n"
    )
    assert seen == []


def test_full_run_stops_on_a_hash_mismatch_or_a_dropped_year(
    raw: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = all_zips(raw)
    seen: list[Any] = []
    use_block(monkeypatch, {}, seen)
    path = stored({})
    pass_gate(monkeypatch, bad=(2003,))
    assert cli.run_full("raw", False, pins, path) == 1
    assert capsys.readouterr().err == (
        "bridgeplan reproduce: the layout gate dropped a year, and the full run"
        " needs every year. Run bridgeplan fetch again.\n"
    )
    write_zip(raw / "2004.zip", [bridge_line("9", "0618")])
    pass_gate(monkeypatch)
    assert cli.run_full("raw", False, pins, path) == 1
    assert pins[2004].sha256 in capsys.readouterr().err
    assert seen == []


def test_full_run_disk_error_has_a_next_step(
    raw: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = all_zips(raw)
    pass_gate(monkeypatch)

    def broken(*args: Any, **more: Any) -> dict[str, Any]:
        raise OSError("disk is full")

    monkeypatch.setattr(full_run, "compute", broken)
    path = stored({})
    assert cli.run_full("raw", False, pins, path) == 1
    assert capsys.readouterr().err == (
        "bridgeplan reproduce: disk is full. Run bridgeplan reproduce again.\n"
    )
