import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from bridgeplan import fetch
from nbi_fixtures import bridge_line, write_zip

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "panel_counts.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("panel_counts", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["panel_counts"] = module
    spec.loader.exec_module(module)
    return module


def pins(folder: Path, years: list[int]) -> dict[int, fetch.Source]:
    out = {}
    for y in years:
        digest = hashlib.sha256((folder / f"{y}.zip").read_bytes()).hexdigest()
        out[y] = fetch.Source(y, "https://www.fhwa.dot.gov/x.zip", digest, 1, 1, 445, 1)
    return out


def two_years(folder: Path) -> None:
    write_zip(folder / "2020.zip", [bridge_line("1", "0618"), bridge_line("2", "0618")])
    write_zip(folder / "2021.zip", [bridge_line("1", "0620")])


def test_prints_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    two_years(tmp_path)
    mod = load()
    sources = pins(tmp_path, [2020, 2021])
    assert mod.main(["x", str(tmp_path), "2020-2021", "1.0"], sources) == 0
    out = capsys.readouterr().out
    assert "rows 3, bridges 2" in out
    assert "2020: read=2, records=2" in out
    assert "transitions 1" in out


def test_missing_and_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = load()
    assert mod.main(["x", str(tmp_path), "2020"]) == 1
    captured = capsys.readouterr()
    assert "Missing" in captured.err
    assert captured.out == ""
    assert mod.main(["x", "-h"]) == 0
    assert "Usage" in capsys.readouterr().out


def test_os_error_is_reported(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    two_years(tmp_path)

    def broken(year: int, path: Path, sources: object = None) -> None:
        raise OSError("disk problem")

    monkeypatch.setattr(fetch, "verify_file", broken)
    assert load().main(["x", str(tmp_path), "2020"]) == 1
    assert "disk problem" in capsys.readouterr().err


def test_truncated_zip_fails_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    two_years(tmp_path)
    mod = load()
    sources = pins(tmp_path, [2020, 2021])
    data = (tmp_path / "2020.zip").read_bytes()
    (tmp_path / "2020.zip").write_bytes(data[: len(data) // 2])
    assert mod.main(["x", str(tmp_path), "2020-2021"], sources) == 1
    assert "sha256 mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("sample", ["abc", "0", "2"])
def test_bad_sample(
    sample: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    two_years(tmp_path)
    mod = load()
    sources = pins(tmp_path, [2020, 2021])
    assert mod.main(["x", str(tmp_path), "2020-2021", sample], sources) == 1
    assert "panel_counts:" in capsys.readouterr().err


def test_bad_years(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = load()
    assert mod.main(["x", str(tmp_path), "20x0"]) == 1
    assert "panel_counts:" in capsys.readouterr().err


def test_year_without_pin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    two_years(tmp_path)
    mod = load()
    assert mod.main(["x", str(tmp_path), "2020"], {}) == 1
    assert "no pinned source" in capsys.readouterr().err


def test_rows_and_columns_print_the_same(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    two_years(tmp_path)
    mod = load()
    sources = pins(tmp_path, [2020, 2021])
    outs = []
    for method in ("rows", "columns"):
        argv = ["x", str(tmp_path), "2020-2021", "1.0", method]
        assert mod.main(argv, sources) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1]
    assert "rows 3, bridges 2" in outs[0]


def test_bad_build_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    two_years(tmp_path)
    mod = load()
    sources = pins(tmp_path, [2020, 2021])
    assert mod.main(["x", str(tmp_path), "2020", "1.0", "fast"], sources) == 1
    assert "rows or columns" in capsys.readouterr().err
