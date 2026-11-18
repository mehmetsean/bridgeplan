import importlib.util
import sys
from pathlib import Path

import pytest

from nbi_fixtures import bridge_line, write_zip

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "panel_counts.py"


def load() -> object:
    spec = importlib.util.spec_from_file_location("panel_counts", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["panel_counts"] = module
    spec.loader.exec_module(module)
    return module


def test_prints_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_zip(
        tmp_path / "2020.zip", [bridge_line("1", "0618"), bridge_line("2", "0618")]
    )
    write_zip(tmp_path / "2021.zip", [bridge_line("1", "0620")])
    mod = load()
    assert mod.main(["x", str(tmp_path), "2020-2021", "1.0"]) == 0  # type: ignore[attr-defined]
    out = capsys.readouterr().out
    assert "rows 3, bridges 2" in out
    assert "2020: read=2, records=2" in out
    assert "transitions 1" in out


def test_missing_and_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = load()
    assert mod.main(["x", str(tmp_path), "2020"]) == 1  # type: ignore[attr-defined]
    assert mod.main(["x", "-h"]) == 0  # type: ignore[attr-defined]
    assert "Usage" in capsys.readouterr().out
