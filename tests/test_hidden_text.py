import json
import unicodedata
from pathlib import Path

import pytest

from bridgeplan import cache, cli, columnar, fetch, measured, outputs, plan_inputs
from bridgeplan.assumptions import load_assumptions
from bridgeplan.safe_text import HIDDEN
from outputs_helpers import hand_result, tiny_panel
from test_cli import make_zips, pass_gate, use_examples

NAME = "h\x07‮x"
ESCAPED = "h\\u0007\\u202ex"


def plain(text: str) -> None:
    assert not [c for c in text if unicodedata.category(c) in HIDDEN and c != "\n"]


def clean(text: str) -> None:
    assert ESCAPED in text
    plain(text)


@pytest.fixture(autouse=True)
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def test_cache_target_errors() -> None:
    link = Path(NAME)
    link.symlink_to("missing")
    with pytest.raises(cache.CacheError, match="symbolic link") as e:
        cache.check_target(link)
    clean(str(e.value))
    folder = Path(NAME + "d")
    folder.mkdir()
    with pytest.raises(cache.CacheError, match="not a regular file") as e:
        cache.check_target(folder)
    plain(str(e.value))
    with pytest.raises(cache.CacheError, match="does not exist") as e:
        cache.check_target(Path(NAME + "m") / "f.npz")
    plain(str(e.value))
    assert "‮" not in str(e.value)
    source = Path(NAME + "s")
    source.write_text("x", encoding="utf-8")
    with pytest.raises(cache.CacheError, match="is an input file") as e:
        cache.check_target(source, [source])
    plain(str(e.value))


def test_cache_load_errors() -> None:
    with pytest.raises(cache.CacheError, match="does not exist") as e:
        cache.load_panel(Path(NAME), {})
    clean(str(e.value))
    Path(NAME).write_bytes(b"not a zip")
    with pytest.raises(cache.CacheError, match="cannot read") as e:
        cache.load_panel(Path(NAME), {})
    clean(str(e.value))


def test_assumptions_and_costs_file_names() -> None:
    Path(NAME).write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="not utf-8 text") as e:
        load_assumptions(Path(NAME))
    clean(str(e.value))
    with pytest.raises(ValueError, match="cannot read as csv text") as e:
        plan_inputs.load_unit_costs(Path(NAME))
    clean(str(e.value))
    Path(NAME).write_text("a,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header must be") as e:
        plan_inputs.load_unit_costs(Path(NAME))
    clean(str(e.value))
    header = ",".join(plan_inputs.HEADER)
    Path(NAME).write_text(header + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows") as e:
        plan_inputs.load_unit_costs(Path(NAME))
    clean(str(e.value))
    Path(NAME).write_text(header + "\n01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 4 cells") as e:
        plan_inputs.load_unit_costs(Path(NAME))
    clean(str(e.value))


def test_measured_file_names() -> None:
    with pytest.raises(measured.MeasuredError, match="is missing") as e:
        measured.read_examples(Path(NAME))
    plain(str(e.value))
    assert "‮" not in str(e.value)
    folder = Path(NAME + "f")
    folder.mkdir()
    (folder / measured.CSV_NAME).write_text("state\nA\n", encoding="ascii")
    with pytest.raises(measured.MeasuredError, match="not a bridgeplan examples") as e:
        measured.read_examples(folder)
    clean(str(e.value))
    (folder / measured.CSV_NAME).write_text("state\n", encoding="ascii")
    with pytest.raises(measured.MeasuredError, match="has no rows") as e:
        measured.read_examples(folder)
    clean(str(e.value))
    Path(NAME).write_text("{", encoding="utf-8")
    with pytest.raises(measured.MeasuredError, match="is not readable") as e:
        measured.load_packaged(Path(NAME))
    clean(str(e.value))
    Path(NAME).write_text(json.dumps({"ci": 1}), encoding="utf-8")
    with pytest.raises(measured.MeasuredError, match="has no ci block") as e:
        measured.load_packaged(Path(NAME))
    clean(str(e.value))


def test_fetch_path_errors(tmp_path: Path) -> None:
    with pytest.raises(fetch.FetchError, match="is outside") as e:
        fetch.safe_out_dir(Path("../" + NAME), tmp_path / "sub")
    plain(str(e.value))
    assert "‮" not in str(e.value)
    (tmp_path / "sub").mkdir()
    Path(NAME).write_text("x", encoding="utf-8")
    with pytest.raises(fetch.FetchError, match="is not a folder") as e:
        fetch.safe_out_dir(Path(NAME), tmp_path)
    plain(str(e.value))
    Path(NAME + "l").symlink_to("sub")
    with pytest.raises(fetch.FetchError, match="goes through a symlink") as e:
        fetch.safe_out_dir(Path(NAME + "l"), tmp_path)
    plain(str(e.value))
    Path(NAME + "z").write_bytes(b"plain")
    with pytest.raises(fetch.FetchError, match="is not a zip file") as e:
        fetch.gate_file(2020, Path(NAME + "z"))
    plain(str(e.value))
    with pytest.raises(fetch.FetchError, match="cannot read") as e:
        fetch.verify_file(2020, Path(NAME + "none"), {2020: make_source()})
    plain(str(e.value))
    with pytest.raises(fetch.FetchError, match="refusing to write") as e:
        fetch.open_new_file(Path(NAME + "l"))
    plain(str(e.value))


def make_source() -> fetch.Source:
    return fetch.Source(2020, "https://www.fhwa.dot.gov/x.zip", "0" * 64, 1, 1, 445, 1)


def test_wrote_lines_are_escaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    assert cli.run_build(str(tmp_path), 1.0, NAME + ".npz", pins) == 0
    clean(capsys.readouterr().out)
    use_examples(monkeypatch)
    assert cli.run_evaluate(str(tmp_path), 0.0025, NAME, pins) == 0
    clean(capsys.readouterr().out)
    monkeypatch.setattr(columnar, "build_panel", lambda *a, **k: tiny_panel())
    assert cli.run_plan(str(tmp_path), 0.25, 1, 1.0, NAME + "p", pins) == 0
    assert "wrote h\\u0007\\u202exp" in capsys.readouterr().out


def test_command_errors_are_escaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = make_zips(tmp_path)
    pass_gate(monkeypatch)
    assert cli.run_build(str(tmp_path), 1.0, NAME + "/p.npz", pins) == 1
    plain(capsys.readouterr().err)
    assert cli.run_plan(NAME, 0.25, 1, 1.0, "p", {}) == 1
    clean(capsys.readouterr().err)
    assert cli.run_evaluate(NAME, 0.25, "p", {}) == 1
    clean(capsys.readouterr().err)
    assert cli.run_reproduce(True, NAME, None, False) == 1
    plain(capsys.readouterr().err)
    assert cli.run_full(NAME, False, {}, Path(NAME + "m")) == 1
    plain(capsys.readouterr().err)
    Path("m.json").write_text('{"full": {}}', encoding="ascii")
    assert cli.run_full(NAME, False, {}, Path("m.json")) == 1
    plain(capsys.readouterr().err)


def test_output_folder_error_is_escaped() -> None:
    Path(NAME).write_text("x", encoding="utf-8")
    with pytest.raises(outputs.OutputError) as e:
        outputs.write_analysis(Path(NAME), hand_result())
    clean(str(e.value))
    folder = Path(NAME + "d")
    folder.mkdir()
    (folder / "plan.csv").mkdir()
    with pytest.raises(outputs.OutputError, match="not a regular file") as e:
        outputs.write_analysis(folder, hand_result())
    plain(str(e.value))
