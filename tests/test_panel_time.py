import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from bridgeplan import fetch
from nbi_fixtures import bridge_line, write_zip

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "panel_time.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("panel_time", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["panel_time"] = module
    spec.loader.exec_module(module)
    return module


def one_year(folder: Path) -> dict[int, fetch.Source]:
    path = folder / "2020.zip"
    write_zip(path, [bridge_line("1", "0618"), bridge_line("2", "0618")])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pin = fetch.Source(2020, "https://www.fhwa.dot.gov/x.zip", digest, 1, 1, 445, 1)
    return {2020: pin}


@pytest.mark.parametrize("method", ["rows", "columns"])
def test_prints_labels(
    method: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", "1.0", method], sources) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "rows=2"
    assert lines[1].startswith("build_seconds=")
    assert int(lines[2].split("=")[1]) > 0
    assert lines[3].startswith("peak_rss_bytes_per_row=")


def test_linux_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sources = one_year(tmp_path)
    module = load()
    monkeypatch.setattr(module.sys, "platform", "linux")
    assert module.main(["x", str(tmp_path), "2020", "1.0"], sources) == 0
    assert "peak_rss_bytes=" in capsys.readouterr().out


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert load().main(["x", "-h"]) == 0
    assert "Usage" in capsys.readouterr().out


def test_missing_zip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert load().main(["x", str(tmp_path), "2020", "1.0"]) == 1
    assert "Missing" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["1.0", "fast"], ["0"], ["abc"]])
def test_bad_arguments(
    args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = one_year(tmp_path)
    assert load().main(["x", str(tmp_path), "2020", *args], sources) == 1
    assert "panel_time:" in capsys.readouterr().err
