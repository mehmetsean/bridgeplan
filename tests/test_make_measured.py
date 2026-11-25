import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from bridgeplan import measured

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def load() -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "make_measured", SCRIPTS / "make_measured.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_ci(folder: Path) -> dict[str, Any]:
    return {
        "schema": 1,
        "settings": {"x": 1},
        "panel": {"rows": 3},
        "baselines": {"a": 0.5},
        "chain": {"b": 0.25},
    }


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    out = tmp_path / "examples"
    shutil.copytree(ROOT / "examples", out)
    return out


def test_build_then_check(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "m.json"
    args = ["--examples", str(copy), "--out", str(out)]
    assert script.main(["build", *args], fake_ci) == 0
    data = json.loads(out.read_text(encoding="ascii"))
    assert data == {"schema": 1, "ci": fake_ci(copy)}
    assert script.main(["--check", *args], fake_ci) == 0
    assert "matches" in capsys.readouterr().out


def test_check_reports_differences(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "m.json"
    args = ["--examples", str(copy), "--out", str(out)]
    script.main(["build", *args], fake_ci)

    def moved(folder: Path) -> dict[str, Any]:
        block = fake_ci(folder)
        block["chain"] = {"b": 0.3}
        block["baselines"] = {"a": 0.5 + 1e-8}
        return block

    assert script.main(["--check", *args], moved) == 1
    err = capsys.readouterr().err
    assert "/chain/b" in err
    assert "/baselines/a" in err


def test_long_problem_lists_are_cut(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "m.json"
    args = ["--examples", str(copy), "--out", str(out)]
    script.main(["build", *args], fake_ci)

    def many(folder: Path) -> dict[str, Any]:
        block = fake_ci(folder)
        block["panel"] = {f"k{i}": i for i in range(40)}
        return block

    assert script.main(["--check", *args], many) == 1
    assert "more" in capsys.readouterr().err


def test_changed_examples_fail_both_commands(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    (copy / "panel_sample.csv").write_text("changed\n", encoding="ascii")
    args = ["--examples", str(copy), "--out", str(tmp_path / "m.json")]
    assert script.main(["--check", *args], fake_ci) == 1
    assert script.main(["build", *args], fake_ci) == 1
    assert "sha256" in capsys.readouterr().err


def test_missing_json_is_a_clear_error(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    args = ["--examples", str(copy), "--out", str(tmp_path / "none.json")]
    assert script.main(["--check", *args], fake_ci) == 1
    assert "not readable" in capsys.readouterr().err


def test_no_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as e:
        load().main([], fake_ci)
    assert e.value.code == 2


def test_the_committed_json_has_the_ci_settings() -> None:
    block = measured.load_packaged()
    assert block["schema"] == measured.SCHEMA
    assert block["settings"] == measured.CI_SETTINGS.describe()
    assert set(block["baselines"]["windows"]) == {"2016", "2019", "2022"}


def test_build_keeps_the_full_block_of_an_existing_file(
    copy: Path, tmp_path: Path
) -> None:
    script = load()
    out = tmp_path / "m.json"
    out.write_text('{"schema": 0, "ci": {"old": 1}, "full": {"b": 2.5}}', "ascii")
    assert (
        script.main(["build", "--examples", str(copy), "--out", str(out)], fake_ci) == 0
    )
    data = json.loads(out.read_text(encoding="ascii"))
    assert data == {"schema": 1, "ci": fake_ci(copy), "full": {"b": 2.5}}


def test_build_stops_on_an_unreadable_existing_file(
    copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load()
    out = tmp_path / "m.json"
    out.write_text("{bad", "ascii")
    assert (
        script.main(["build", "--examples", str(copy), "--out", str(out)], fake_ci) == 1
    )
    assert "is not readable" in capsys.readouterr().err
    assert out.read_text(encoding="ascii") == "{bad"
