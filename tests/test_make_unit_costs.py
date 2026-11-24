import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from bridgeplan.plan_inputs import load_unit_costs

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "tests" / "fixtures" / "unit_costs_page.html"
EXPECTED = (
    "fips,state,nhs_usd_per_sqft,non_nhs_usd_per_sqft\n"
    "01,Alabama,246,215\n"
    "11,District of Columbia,393,410\n"
    "72,Puerto Rico,229,410\n"
)


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_unit_costs", ROOT / "scripts" / "make_unit_costs.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_unit_costs"] = module
    spec.loader.exec_module(module)
    return module


def test_fixture_page_gives_the_expected_csv() -> None:
    script = load()
    rows = script.parse_page(PAGE.read_text(encoding="utf-8"), 3)
    assert script.to_csv(rows) == EXPECTED


def test_fixture_values_match_the_committed_csv() -> None:
    costs = load_unit_costs()
    for fips, name, nhs, non in load().parse_page(PAGE.read_text(encoding="utf-8"), 3):
        assert costs.names[fips] == name
        assert (costs.nhs[fips], costs.non_nhs[fips]) == (int(nhs), int(non))


def test_build_then_check(tmp_path: Path) -> None:
    script = load()
    out = tmp_path / "c.csv"
    assert script.main(["build", str(PAGE), "--out", str(out), "--rows", "3"]) == 0
    assert out.read_text(encoding="utf-8") == EXPECTED
    assert script.main(["check", str(PAGE), "--csv", str(out), "--rows", "3"]) == 0
    out.write_text(EXPECTED.replace("246", "247"), encoding="utf-8")
    assert script.main(["check", str(PAGE), "--csv", str(out), "--rows", "3"]) == 1


def test_check_defaults_to_the_committed_csv() -> None:
    assert load().main(["check", str(PAGE), "--rows", "3"]) == 1


def test_missing_page_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert load().main(["check", str(tmp_path / "none.html")]) == 1
    assert "error: " in capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("Alabama</th><td>29", "Alabam</th><td>29", "table a: unknown state 'Alabam'"),
        ("<td>246</td>", "<td></td>", "table a: Alabama has an empty cell"),
        ("<td>246</td>", "<td>300</td>", "table a: Alabama cost times area is off by"),
        ("Totals", "Sum", "table a: no Totals row"),
    ],
)
def test_bad_pages(old: str, new: str, message: str) -> None:
    text = PAGE.read_text(encoding="utf-8").replace(old, new, 1)
    with pytest.raises(ValueError, match=re.escape(message)):
        load().parse_page(text)


def test_tables_with_different_states() -> None:
    text = PAGE.read_text(encoding="utf-8")
    head, tail = text.split('<table id="b">')
    tail = tail.replace("Alabama", "Alaska", 1)
    with pytest.raises(ValueError, match=re.escape("tables a and b list different")):
        load().parse_page(head + '<table id="b">' + tail)


def test_no_tables() -> None:
    with pytest.raises(ValueError, match=re.escape("table a: no Totals row")):
        load().parse_page("<html></html>")


def test_row_count_must_be_52() -> None:
    text = PAGE.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("expected 52 states, got 3")):
        load().parse_page(text)


def test_row_before_any_table_is_not_a_crash() -> None:
    with pytest.raises(ValueError, match=re.escape("table a: no Totals row")):
        load().parse_page("<tr><td>x</td></tr>")


def test_wrong_row_count_on_the_command_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert load().main(["check", str(PAGE)]) == 1
    assert "error: expected 52 states, got 3" in capsys.readouterr().err
