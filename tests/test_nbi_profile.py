import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from nbi_fixtures import make_line

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "nbi_profile.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("nbi_profile", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["nbi_profile"] = module
    spec.loader.exec_module(module)
    return module


def write_year(folder: Path, year: int, lines: list[str], extra: bool = True) -> None:
    with zipfile.ZipFile(folder / f"{year}.zip", "w") as z:
        z.writestr("aa.txt", "\r\n".join(lines) + "\r\n\r\n")
        if extra:
            z.writestr("count.xls", b"skip")


def test_profile_year_counts_records(tmp_path: Path) -> None:
    mod = load_script()
    lines = [
        make_line(432),
        make_line(432),
        make_line(432, record_type="2", deck=" "),
        make_line(427),
        make_line(427, record_type="2", deck=" ", year_built="1200", nhs="9"),
        "x" * 300,
    ]
    write_year(tmp_path, 2005, lines)
    p = mod.profile_year(2005, tmp_path / "2005.zip")
    assert p.record_length == 432
    assert p.same_length == 3
    assert p.other_length == 3
    assert p.other_with_5a_1 == 1
    assert p.not_5a_1 == 3
    assert p.not_5a_1_blank_58 == 2
    assert dict(p.other_tails) == {427: 2, 300: 1}
    assert p.other_checked == 2
    assert p.other_item_27_ok == 1
    assert p.other_item_104_ok == 1
    assert p.unzipped_bytes > p.zip_bytes - 500
    assert mod.table_row(p).startswith("| 2005 | ")
    assert "300: 1, 427: 2" in mod.detail_row(p)
    assert "50.0%" in mod.detail_row(p)


def test_detail_row_without_other_length_records(tmp_path: Path) -> None:
    mod = load_script()
    write_year(tmp_path, 2024, [make_line(445)], extra=False)
    p = mod.profile_year(2024, tmp_path / "2024.zip")
    assert mod.detail_row(p) == "| 2024 | none | 0 | 0 | none | none |"


def test_main_prints_every_year(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = load_script()
    for year in range(2000, 2026):
        write_year(tmp_path, year, [make_line(mod.nbi.expected_length(year))])
    assert mod.main(["nbi_profile.py", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("| 20") >= 26
    assert "Totals:" in out
    assert "| Year | Zip MB" in out


def test_main_reports_a_missing_zip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = load_script()
    assert mod.main(["nbi_profile.py", str(tmp_path)]) == 1
    assert "Run bridgeplan fetch first" in capsys.readouterr().err


def test_main_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    mod = load_script()
    assert mod.main(["nbi_profile.py", "--help"]) == 0
    assert "Usage:" in capsys.readouterr().out
