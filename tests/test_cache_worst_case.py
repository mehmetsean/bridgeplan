import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

from bridgeplan import cache

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "cache_worst_case.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cache_worst_case", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["cache_worst_case"] = module
    spec.loader.exec_module(module)
    return module


def test_craft_then_load(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = load()
    path = tmp_path / "a.npz"
    assert script.main(["x", "craft", str(path), "50", "5"]) == 0
    assert script.main(["x", "load", str(path)]) == 0
    out = capsys.readouterr().out
    assert "loaded 50 " in out
    assert "peak_rss_bytes" in out


def test_craft_refuses_an_existing_path(tmp_path: Path) -> None:
    script = load()
    path = tmp_path / "a.npz"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        script.craft(path, 10, 2)
    assert path.read_bytes() == b"keep"


def test_load_refuses_a_file_over_the_key_cap(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = load()
    path = tmp_path / "a.npz"
    script.craft(path, 10, 6)
    monkeypatch.setattr(cache, "MAX_KEYS", 5)
    script.load(path)
    out = capsys.readouterr().out
    assert "refused" in out
    assert "peak_rss_bytes" in out


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["bogus", "f"],
        ["load"],
        ["craft", "f", "1"],
        ["craft", "f", "1", "1", "extra"],
        ["craft", "f", "1", "x"],
        ["craft", "f", "x", "1"],
        ["load", "f", "extra"],
    ],
)
def test_bad_arguments_give_a_usage_error(
    args: list[str], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    script = load()
    args = [a if a != "f" else str(tmp_path / "never.npz") for a in args]
    assert script.main(["x", *args]) == 2
    captured = capsys.readouterr()
    assert "Usage" in captured.err
    assert captured.out == ""
    assert not (tmp_path / "never.npz").exists()


def test_run_as_a_script_exits_with_the_usage_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["cache_worst_case.py"])
    with pytest.raises(SystemExit) as info:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert info.value.code == 2
