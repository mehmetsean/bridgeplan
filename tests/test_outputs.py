import csv
import io
import re
import tempfile
from dataclasses import fields, replace
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import outputs
from bridgeplan.assumptions import Assumptions
from bridgeplan.safe_text import shown
from bridgeplan.types import BridgeKey
from outputs_helpers import hand_result, small_result, with_seconds

FORMULA = "=+-@\t\r"
TEXT = st.text()


def gap(*parts: str) -> str:
    return ".*".join(re.escape(p) for p in parts)


def parse(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text, newline="")))


@pytest.mark.parametrize("first", list(FORMULA))
def test_text_cells_with_a_formula_start_get_an_apostrophe(first: str) -> None:
    assert outputs.csv_cell(first + "1+2") == "'" + first + "1+2"


def test_other_cells_stay_as_they_are() -> None:
    assert outputs.csv_cell("A1") == "A1"
    assert outputs.csv_cell("'x") == "'x"
    assert outputs.csv_cell("") == ""
    assert outputs.csv_cell(7) == "7"
    assert outputs.csv_cell(-1.5) == "-1.5"
    assert outputs.csv_cell(0.1) == "0.1"


@given(TEXT)
def test_no_text_cell_starts_with_a_formula_character(text: str) -> None:
    cell = outputs.csv_cell(text)
    assert cell in (text, "'" + text)
    assert not cell.startswith(tuple(FORMULA))


@given(st.lists(TEXT, min_size=1, max_size=4))
@settings(max_examples=60)
def test_hostile_keys_survive_the_csv_round_trip(names: list[str]) -> None:
    base = hand_result()
    keys = tuple(BridgeKey(n, n) for n in names)
    rows = parse(
        outputs.plan_csv(replace(base, keys=(keys * 3)[:3] if len(keys) < 3 else keys))
    )
    assert len(rows) == 3
    for row in rows[1:]:
        assert len(row) == 6
        assert not row[0].startswith(tuple(FORMULA))
        assert not row[1].startswith(tuple(FORMULA))


def test_plan_csv_hand_values() -> None:
    assert outputs.plan_csv(hand_result()) == (
        "state,structure,action,year,cost,benefit\n"
        "02,'=cmd,rehab,1,40.5,2.5\n"
        "01,A1,replace,2,100.0,5.0\n"
    )


def test_metrics_csv_hand_values() -> None:
    text = outputs.metrics_csv(hand_result())
    head, row = text.splitlines()
    assert head == (
        "method,avoided,avoided_lower,avoided_upper,avoided_per_dollar,"
        "per_dollar_lower,per_dollar_upper,treated_bridges,"
        + ",".join(f"spend_year_{t}" for t in range(1, 11))
        + ",poor_share_year_10,poor_share_mean"
    )
    cells = row.split(",")
    assert cells[:4] == ["milp", "7.5", "6.0", "9.0"]
    assert cells[5:8] == ["0.04", "0.06", "2"]
    assert cells[8:11] == ["40.5", "100.0", "0.0"]
    assert cells[-2:] == ["0.25", "0.5"]
    assert len(cells) == 8 + 10 + 2


def test_a_hostile_status_is_escaped_in_html_and_markdown() -> None:
    bad = '<script>alert("x")</script> | `a`'
    result = hand_result(status=bad)
    page = outputs.analysis_html(result)
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "&quot;x&quot;" in page
    note = outputs.analysis_md(result)
    assert "<script>" not in note
    assert "\\<script\\>" in note
    assert "\\|" in note
    assert "\\`a\\`" in note


def test_html_escapes_every_dynamic_value() -> None:
    result = hand_result()
    marker = "<b>&"
    result = replace(result, fixed=((marker, marker),))
    page = outputs.analysis_html(result)
    assert "<b>" not in page
    assert page.count("&lt;b&gt;&amp;") == 2


def test_analysis_lists_the_required_content() -> None:
    result = small_result()
    for text in (outputs.analysis_md(result), outputs.analysis_html(result)):
        for name in [*(f.name for f in fields(Assumptions)), "kappa"]:
            assert name in text.replace("\\_", "_")
        for label in (
            "solver status",
            "objective",
            "dual bound",
            "nodes",
            "time seconds",
            "LP bound",
            "fractional bridges F",
        ):
            assert label in text
    page = outputs.analysis_html(result)
    note = outputs.analysis_md(result)
    for fixed in (
        outputs.NOT_OWNER,
        outputs.STATE_COST,
        outputs.NOTICE,
        outputs.DISCLAIMER,
        outputs.SOURCE_NOTE,
    ):
        assert outputs.esc(fixed) in page
        assert outputs.md_text(fixed) in note
        assert "optimal" in text
        assert "https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm" in text


def test_notices_have_the_exact_wording() -> None:
    assert outputs.DISCLAIMER.startswith(
        "Decision support only, not engineering, legal, tax, accounting, financial"
        " or assurance advice."
    )
    assert outputs.NOTICE.endswith("https://www.linkedin.com/in/mstuzunkan")
    assert "Commercial use needs a paid license" in outputs.NOTICE


def test_write_makes_the_five_files(tmp_path: Path) -> None:
    out = tmp_path / "plan"
    outputs.write_analysis(out, hand_result())
    names = sorted(p.name for p in out.iterdir())
    assert names == [
        "README.txt",
        "analysis.html",
        "analysis.md",
        "metrics.csv",
        "plan.csv",
    ]
    readme = (out / "README.txt").read_text(encoding="utf-8")
    assert outputs.NOTICE in readme
    assert outputs.DISCLAIMER in readme
    assert outputs.SOURCE_NOTE in readme


def test_write_keeps_an_existing_readme(tmp_path: Path) -> None:
    (tmp_path / "README.txt").write_text("mine", encoding="utf-8")
    outputs.write_analysis(tmp_path, hand_result())
    assert (tmp_path / "README.txt").read_text(encoding="utf-8") == "mine"
    assert (tmp_path / "plan.csv").is_file()


def test_write_refuses_a_symlinked_file_and_leaves_the_target(tmp_path: Path) -> None:
    keep = tmp_path / "keep.txt"
    keep.write_text("safe", encoding="utf-8")
    out = tmp_path / "o"
    out.mkdir()
    (out / "plan.csv").symlink_to(keep)
    with pytest.raises(
        outputs.OutputError, match=gap("plan.csv in ", " is a symbolic link")
    ):
        outputs.write_analysis(out, hand_result())
    assert keep.read_text(encoding="utf-8") == "safe"
    assert not (out / "metrics.csv").exists()


def test_write_refuses_a_symlinked_readme(tmp_path: Path) -> None:
    keep = tmp_path / "keep.txt"
    keep.write_text("safe", encoding="utf-8")
    out = tmp_path / "o"
    out.mkdir()
    (out / "README.txt").symlink_to(keep)
    with pytest.raises(
        outputs.OutputError, match=gap("README.txt in ", " is a symbolic link")
    ):
        outputs.write_analysis(out, hand_result())
    assert keep.read_text(encoding="utf-8") == "safe"


def test_write_refuses_a_folder_in_place_of_a_file(tmp_path: Path) -> None:
    (tmp_path / "analysis.md").mkdir()
    with pytest.raises(
        outputs.OutputError, match=gap("analysis.md in ", " is not a regular file")
    ):
        outputs.write_analysis(tmp_path, hand_result())
    assert not (tmp_path / "plan.csv").exists()


def test_write_refuses_a_symlinked_or_plain_file_as_the_folder(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(
        outputs.OutputError, match=re.escape(" is not a normal folder.")
    ):
        outputs.write_analysis(link, hand_result())
    plain = tmp_path / "plain"
    plain.write_text("x", encoding="utf-8")
    with pytest.raises(
        outputs.OutputError, match=re.escape(" is not a normal folder.")
    ):
        outputs.write_analysis(plain, hand_result())
    assert list(real.iterdir()) == []


def test_target_outside_the_folder_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(
        outputs.OutputError, match=gap("x.csv in ", " is outside the output folder")
    ):
        outputs.check_target(tmp_path / "x.csv", out)


def test_error_text_is_cut_and_escaped(tmp_path: Path) -> None:
    hostile = "a\x07‮" + "b" * 200
    plain = tmp_path / hostile
    plain.write_text("x", encoding="utf-8")
    with pytest.raises(outputs.OutputError) as e:
        outputs.write_analysis(plain, hand_result())
    assert "\x07" not in str(e.value)
    assert "‮" not in str(e.value)
    assert len(str(e.value)) < 200


def test_shown_cuts_to_the_limit_and_escapes_hidden_characters() -> None:
    text = "x\x00‮\U000e0001\ud800" + "y" * 100
    out = shown(text)
    assert out.startswith("x\\u0000\\u202e\\U000e0001\\ud800")
    assert out.endswith("y" * 75 + "...")
    assert shown("plain") == "plain"
    assert shown("z" * 80) == "z" * 80
    assert shown("z" * 81) == "z" * 80 + "..."


@given(st.text())
def test_shown_never_returns_hidden_characters(text: str) -> None:
    out = shown(text)
    assert re.fullmatch(r"[^\x00-\x08\x0e-\x1f\x7f‪-‮⁦-⁩]*", out)
    assert len(out) <= 80 * 10 + 3


def test_outputs_are_byte_identical_for_one_seed(tmp_path: Path) -> None:
    first = with_seconds(small_result(), 1.0)
    second = with_seconds(small_result(), 1.0)
    outputs.write_analysis(tmp_path / "a", first)
    outputs.write_analysis(tmp_path / "b", second)
    names = ["metrics.csv", "plan.csv", "analysis.md", "analysis.html", "README.txt"]
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()
        assert (tmp_path / "a" / name).stat().st_size > 0


def test_only_the_solver_time_line_changes_between_runs(tmp_path: Path) -> None:
    base = small_result()
    outputs.write_analysis(tmp_path / "a", with_seconds(base, 1.0))
    outputs.write_analysis(tmp_path / "b", with_seconds(base, 2.5))
    for name in ("metrics.csv", "plan.csv", "README.txt"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()
    for name in ("analysis.md", "analysis.html"):
        one = (tmp_path / "a" / name).read_text(encoding="utf-8").splitlines()
        two = (tmp_path / "b" / name).read_text(encoding="utf-8").splitlines()
        changed = [x for x, y in zip(one, two, strict=True) if x != y]
        assert len(one) == len(two)
        assert len(changed) == 1
        assert "time seconds" in changed[0]


@given(st.integers(min_value=0, max_value=0o777))
@settings(max_examples=40, deadline=None)
def test_write_never_raises_more_than_a_clean_error_for_any_folder_mode(
    mode: int,
) -> None:
    with tempfile.TemporaryDirectory() as name:
        out = Path(name) / "o"
        out.mkdir()
        out.chmod(mode)
        try:
            outputs.write_analysis(out, hand_result())
        except (outputs.OutputError, OSError):
            assert not (mode & 0o300 == 0o300)
        else:
            assert mode & 0o300 == 0o300
        finally:
            out.chmod(0o700)
