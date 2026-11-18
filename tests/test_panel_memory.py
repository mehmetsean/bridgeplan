import hashlib
import importlib.util
import sys
import tracemalloc
from pathlib import Path
from types import ModuleType

import pytest

from bridgeplan import fetch
from nbi_fixtures import bridge_line, write_zip

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "panel_memory.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("panel_memory", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["panel_memory"] = module
    spec.loader.exec_module(module)
    return module


def one_year(folder: Path) -> dict[int, fetch.Source]:
    path = folder / "2020.zip"
    write_zip(path, [bridge_line("1", "0618"), bridge_line("2", "0618")])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pin = fetch.Source(2020, "https://www.fhwa.dot.gov/x.zip", digest, 1, 1, 445, 1)
    return {2020: pin}


def test_prints_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", "1.0"], sources) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "rows=2"
    assert lines[1].startswith("kept_bytes_per_row=")
    assert lines[2].startswith("peak_bytes_per_row=")


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert load().main(["x", "-h"]) == 0
    assert "Usage" in capsys.readouterr().out


@pytest.mark.parametrize("sample", ["0", "1.5"])
def test_bad_sample(
    sample: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", sample], sources) == 1
    assert "sample must be" in capsys.readouterr().err


def test_sample_not_a_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", "abc"], sources) == 1
    assert "panel_memory:" in capsys.readouterr().err


def test_missing_zip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert load().main(["x", str(tmp_path), "2020", "1.0"]) == 1
    captured = capsys.readouterr()
    assert "Missing" in captured.err
    assert captured.out == ""


def test_os_error_is_reported(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = one_year(tmp_path)

    def broken(*args: object) -> None:
        raise OSError("cannot read")

    monkeypatch.setattr(fetch, "verify_file", broken)
    assert load().main(["x", str(tmp_path), "2020", "1.0"], sources) == 1
    captured = capsys.readouterr()
    assert "cannot read" in captured.err
    assert captured.out == ""


def test_tracing_stops_after_a_failed_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = one_year(tmp_path)
    module = load()

    def broken(*args: object) -> None:
        raise ValueError("bad build")

    monkeypatch.setitem(module.METHODS, "columns", broken)
    assert module.main(["x", str(tmp_path), "2020", "1.0"], sources) == 1
    assert not tracemalloc.is_tracing()


def test_hash_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sources = one_year(tmp_path)
    (tmp_path / "2020.zip").write_bytes(b"changed")
    assert load().main(["x", str(tmp_path), "2020", "1.0"], sources) == 1
    captured = capsys.readouterr()
    assert "sha256 mismatch" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("method", ["rows", "columns"])
def test_both_builds_print_rows(
    method: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", "1.0", method], sources) == 0
    assert capsys.readouterr().out.splitlines()[0] == "rows=2"


def test_bad_build_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", "1.0", "fast"], sources) == 1
    assert "rows or columns" in capsys.readouterr().err
