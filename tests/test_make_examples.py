import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from bridgeplan import fetch, nbi
from nbi_fixtures import bridge_line, write_zip

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_examples.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_examples", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_examples"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def small_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nbi, "MIN_SAMPLE", 1)


def setup(tmp_path: Path) -> tuple[Path, Path, dict[int, fetch.Source]]:
    raw = tmp_path / "raw"
    out = tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    write_zip(raw / "2020.zip", [bridge_line("1", "0618"), bridge_line("2", "0618")])
    write_zip(raw / "2021.zip", [bridge_line("1", "0620")])
    sources = {}
    for y in (2020, 2021):
        digest = hashlib.sha256((raw / f"{y}.zip").read_bytes()).hexdigest()
        url = "https://www.fhwa.dot.gov/x.zip"
        sources[y] = fetch.Source(y, url, digest, 1, 1, 445, 1)
    return raw, out, sources


def test_build_writes_files_and_check_passes(tmp_path: Path) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    manifest = mod.build(raw, out, 1.0, sources)
    assert manifest["rows"] == 3
    assert manifest["bridges"] == 2
    assert sorted(p.name for p in out.iterdir()) == [
        "README.txt",
        "manifest.json",
        "panel_sample.csv",
    ]
    with (out / "panel_sample.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert list(rows[0]) == list(mod.HEADER)
    assert rows[0]["rating"] == "6"
    assert "All rights reserved" in (out / "README.txt").read_text()
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["source"]["2020"]["sha256"] == sources[2020].sha256
    assert mod.check(out, sources) == ["sample is 1.0, expected 0.0025"]


def test_build_is_repeatable(tmp_path: Path) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    mod.build(raw, out, 0.0025, sources)
    first = (out / "manifest.json").read_bytes()
    mod.build(raw, out, 0.0025, sources)
    assert (out / "manifest.json").read_bytes() == first
    assert mod.check(out, sources) == []


def test_sample_keeps_fewer_bridges(tmp_path: Path) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    manifest = mod.build(raw, out, 0.0025, sources)
    assert manifest["bridges"] <= 2


def test_check_finds_problems(tmp_path: Path) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    mod.build(raw, out, 1.0, sources)
    (out / "panel_sample.csv").write_text("state,structure\n")
    (out / "extra.txt").write_text("x")
    (out / "README.txt").unlink()
    problems = mod.check(out, sources)
    assert "panel_sample.csv does not match its sha256" in problems
    assert "README.txt is missing" in problems
    assert "extra.txt is not in the manifest" in problems
    assert "panel_sample.csv row count differs from the manifest" in problems


def test_check_finds_changed_pin_and_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    mod.build(raw, out, 0.0025, sources)
    changed = {**sources, 2020: fetch.Source(2020, "u", "0" * 64, 1, 1, 445, 1)}
    assert mod.check(out, changed) == ["source pin for 2020 differs from sources.json"]
    monkeypatch.setattr(mod, "MAX_BYTES", 10)
    assert any("over 10" in p for p in mod.check(out, sources))
    with pytest.raises(mod.ExamplesError, match="over 10"):
        mod.build(raw, out, 0.0025, sources)


def test_check_without_or_with_bad_manifest(tmp_path: Path) -> None:
    mod = load()
    assert "is missing" in mod.check(tmp_path)[0]
    (tmp_path / "manifest.json").write_text("{")
    assert "not readable" in mod.check(tmp_path)[0]


def test_build_refuses_bad_input(tmp_path: Path) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    with pytest.raises(mod.ExamplesError, match="does not exist"):
        mod.build(raw, tmp_path / "nope", 1.0, sources)
    (raw / "2020.zip").write_bytes(b"changed")
    with pytest.raises(fetch.FetchError):
        mod.build(raw, out, 1.0, sources)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(fetch.FetchError):
        mod.build(empty, out, 1.0, sources)


def test_build_refuses_gate_drop(tmp_path: Path) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    write_zip(raw / "2022.zip", ["short line"])
    digest = hashlib.sha256((raw / "2022.zip").read_bytes()).hexdigest()
    sources[2022] = fetch.Source(2022, "u", digest, 1, 1, 445, 1)
    with pytest.raises(mod.ExamplesError, match="gate dropped"):
        mod.build(raw, out, 1.0, sources)


def test_main_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = load()
    raw, out, sources = setup(tmp_path)
    assert mod.main(["--check", "--out", str(out)], sources) == 1
    assert "is missing" in capsys.readouterr().err
    args = ["build", str(raw), "--out", str(out), "--sample", "0.0025"]
    assert mod.main(args, sources) == 0
    assert "wrote" in capsys.readouterr().out
    assert mod.main(["--check", "--out", str(out)], sources) == 0
    assert "matches its manifest" in capsys.readouterr().out
    assert mod.main(["build", str(raw), "--sample", "0"], sources) == 1
    assert "sample" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        mod.main([])
