import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from nbi_fixtures import bridge_line, write_zip

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "panel_memory.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("panel_memory", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["panel_memory"] = module
    spec.loader.exec_module(module)
    return module


def test_prints_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_zip(
        tmp_path / "2020.zip", [bridge_line("1", "0618"), bridge_line("2", "0618")]
    )
    assert load().main(["x", str(tmp_path), "2020", "1.0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "rows=2"
    assert lines[1].startswith("kept_bytes_per_row=")
    assert lines[2].startswith("peak_bytes_per_row=")


def test_help_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = load()
    assert mod.main(["x", "-h"]) == 0
    assert "Usage" in capsys.readouterr().out
    assert mod.main(["x", str(tmp_path), "2020", "0.5"]) == 1
    assert mod.main(["x", str(tmp_path), "2020", "abc"]) == 1
    assert "panel_memory:" in capsys.readouterr().err
