import csv
import io
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import cli, outputs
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


@pytest.mark.parametrize("lead", [" ", "\n", "  \n ", "\u00a0", "\x0b", "\x0c"])
@pytest.mark.parametrize("first", list("=+-@"))
def test_a_formula_after_leading_white_space_gets_an_apostrophe(
    lead: str, first: str
) -> None:
    text = lead + first + "1+2"
    assert outputs.csv_cell(text) == "'" + text


@pytest.mark.parametrize("lead", ["\ufeff", "\u200b", "\u200d", "\u2060", " \u200b "])
@pytest.mark.parametrize("first", list("=+-@"))
def test_a_formula_after_invisible_characters_gets_an_apostrophe(
    lead: str, first: str
) -> None:
    text = lead + first + "1+2"
    assert outputs.csv_cell(text) == "'" + text


def test_numpy_numbers_and_bools_are_written_as_numbers() -> None:
    assert outputs.csv_cell(np.int64(-7)) == "-7"
    assert outputs.csv_cell(np.uint8(3)) == "3"
    assert outputs.csv_cell(np.float64(-0.5)) == "-0.5"
    assert outputs.csv_cell(np.float32(0.25)) == "0.25"
    assert outputs.csv_cell(np.bool_(True)) == "1"
    assert outputs.csv_cell(False) == "0"
    assert outputs.csv_cell(True) == "1"
    assert outputs.csv_cell(-3) == "-3"


@pytest.mark.parametrize("bad", [None, b"x", [1], 1 + 2j])
def test_other_cell_types_are_refused(bad: object) -> None:
    with pytest.raises(TypeError, match=re.escape("csv cell must be text or a number")):
        outputs.csv_cell(bad)


def test_text_that_starts_with_an_apostrophe_is_written_as_it_is() -> None:
    assert outputs.csv_cell("'=1+2") == "'=1+2"
    assert outputs.csv_cell(" '=1") == " '=1"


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
    assert not cell.lstrip().startswith(tuple(FORMULA))
    assert not outputs._visible(cell).startswith(tuple(FORMULA))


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
    assert cells[-2:] == ["0.25", "0.1375"]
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
        assert "calibration.csv is not written by this version" in text
        assert "calibration.csv comes from" not in text
        assert "planned to come from" in text


FULL_DISCLAIMER = (
    "Decision support only, not engineering, legal, tax, accounting, financial or "
    "assurance advice. Not a bridge inspection, safety assessment or load rating. "
    "No guarantee of compliance with any rule or of any result. Condition ratings "
    "are inspector judgments from visual inspections. Forecasts are statistical, "
    "are expected to be wrong for many single bridges, and rest on the assumptions "
    "shown. Do not use for route clearance. "
    "Not affiliated with or endorsed by FHWA or USDOT."
)
ROOT = Path(__file__).resolve().parent.parent


def test_every_copy_of_the_disclaimer_is_the_full_wording() -> None:
    assert outputs.DISCLAIMER == FULL_DISCLAIMER
    assert FULL_DISCLAIMER in (ROOT / "README.md").read_text(encoding="utf-8")
    assert FULL_DISCLAIMER in (ROOT / "docs" / "spec.md").read_text(encoding="utf-8")
    flat = " ".join((ROOT / "examples" / "README.txt").read_text().split())
    assert FULL_DISCLAIMER in flat


def test_no_file_keeps_the_short_disclaimer() -> None:
    short = "tax, accounting or financial advice"
    found = 0
    for path in [*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md")]:
        found += 1
        assert short not in " ".join(path.read_text(encoding="utf-8").split())
    for path in [*ROOT.glob("examples/*.txt"), *ROOT.glob("scripts/*.py")]:
        found += 1
        assert short not in " ".join(path.read_text(encoding="utf-8").split())
    assert found > 5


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


SUBPROCESS_CODE = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from bridgeplan import cli, outputs
from outputs_helpers import small_result
outputs.write_analysis(Path(sys.argv[2]), small_result())
"""


def test_two_separate_processes_give_the_same_files_but_the_time_line(
    tmp_path: Path,
) -> None:
    here = str(Path(__file__).resolve().parent)
    for name in ("a", "b"):
        done = subprocess.run(
            [sys.executable, "-c", SUBPROCESS_CODE, here, str(tmp_path / name)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
    first = small_result()
    assert first.milp.status == "optimal"
    for name in ("metrics.csv", "plan.csv", "README.txt"):
        one = (tmp_path / "a" / name).read_bytes()
        assert one == (tmp_path / "b" / name).read_bytes()
        assert len(one) > 0
    for name in ("analysis.md", "analysis.html"):
        lines_a = (tmp_path / "a" / name).read_text(encoding="utf-8").splitlines()
        lines_b = (tmp_path / "b" / name).read_text(encoding="utf-8").splitlines()
        assert len(lines_a) == len(lines_b) > 20
        changed = [x for x, y in zip(lines_a, lines_b, strict=True) if x != y]
        assert all("time seconds" in line for line in changed)


def test_docs_state_the_determinism_limit_and_the_write_rules() -> None:
    def flat(*parts: str) -> str:
        return " ".join((ROOT.joinpath(*parts)).read_text(encoding="utf-8").split())

    adr = flat("docs", "adr", "0023-plan-outputs-and-command.md")
    assert "Status: Accepted" in adr
    assert "Same seed, same files, only when the MILP status is optimal" in adr
    assert "Writes are not atomic" in adr
    assert "Same seed, same bytes" not in adr
    spec = flat("docs", "spec.md")
    assert "only when the MILP status is optimal" in spec
    assert "A solver time limit makes the objective, gap, nodes and plan" in spec
    assert "Two runs with the same seed give the same bytes" not in spec
    readme = flat("README.md")
    assert "when the solver status is optimal" in readme
    assert "a failed run can leave some new and some old files" in readme
    assert "A rerun replaces the four files and keeps an existing README.txt" in readme
    assert "The checks below are the ones CI runs" in readme


def test_an_open_bound_and_gap_read_as_open_with_the_right_note() -> None:
    base = hand_result()
    cases = (
        ("incumbent", outputs.NO_LP),
        ("fix_and_solve", outputs.HEURISTIC),
    )
    for step, note in cases:
        milp = replace(
            base.milp,
            status="time_limit",
            heuristic=True,
            step=step,
            dual_bound=math.inf,
            gap=math.inf,
        )
        found = replace(base, milp=milp)
        for text in (outputs.analysis_md(found), outputs.analysis_html(found)):
            assert "inf" not in text.replace("information", "")
            assert "open" in text
            assert step in text.replace("\\_", "_")
            assert note in text
            other = outputs.HEURISTIC if note == outputs.NO_LP else outputs.NO_LP
            assert other not in text


def test_a_missing_lp_result_prints_n_a_for_the_bound_and_the_count() -> None:
    base = hand_result()
    found = replace(base, milp=replace(base.milp, lp_bound=math.nan, fractional=0))
    for text in (outputs.analysis_md(found), outputs.analysis_html(found)):
        assert not re.search(r"\bnan\b", text)
        assert "n/a" in text
    assert outputs.lp_bound_text(found.milp) == "n/a"
    assert outputs.fractional_text(found.milp) == "n/a"
    assert "LP bound n/a, fractional bridges n/a" in cli.plan_lines(found)[-1]


def test_a_finished_run_has_no_heuristic_note() -> None:
    text = outputs.analysis_md(hand_result())
    assert outputs.HEURISTIC not in text
    assert outputs.NO_LP not in text
    assert "milp_optimal" in text.replace("\\_", "_")
