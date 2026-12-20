import json
import os
import re
import struct
import subprocess
import tomllib
from pathlib import Path

import pytest

import bridgeplan
from bridgeplan import outputs
from outputs_helpers import hand_result
from test_bench_plan import bench
from test_plan_properties import MAX_BRIDGES, MAX_YEARS

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "docs" / "screenshots"
LICENSE_TEXT = (
    "All rights reserved. You may view the code and run it to evaluate it. "
    "Commercial use needs a paid license from Mehmet Tuzunkan: "
    "https://www.linkedin.com/in/mstuzunkan"
)
PLAIN_CHUNKS = {"IHDR", "PLTE", "IDAT", "IEND", "sRGB", "gAMA", "tRNS", "pHYs"}
IMAGE_TYPES = (".jpg", ".jpeg", ".gif", ".webp", ".heic", ".bmp", ".tiff")
MAX_SHOT_BYTES = 300_000


def read(*parts: str) -> str:
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


CONSTRAINTS = "-c constraints.txt"


def unpinned_installs(workflow: str) -> list[str]:
    lines = [x.strip() for x in workflow.splitlines() if "pip install" in x]
    return [x for x in lines if CONSTRAINTS not in x]


def test_every_ci_pip_install_uses_the_constraints_file() -> None:
    folder = ROOT / ".github" / "workflows"
    flows = {p.name: p.read_text(encoding="utf-8") for p in folder.glob("*.yml")}
    assert flows["ci.yml"].count("pip install") == 3
    for name, text in flows.items():
        assert unpinned_installs(text) == [], name


def test_the_constraints_check_finds_an_install_without_the_file() -> None:
    broken = (
        '      - run: python -m pip install -c constraints.txt -e ".[dev]"\n'
        '      - run: python -m pip install -e ".[dev]"\n'
    )
    assert unpinned_installs(broken) == ['- run: python -m pip install -e ".[dev]"']


def test_the_constraints_pin_numpy_and_highspy_for_every_python() -> None:
    assert read("constraints.txt").splitlines() == [
        'numpy==2.4.6; python_version < "3.12"',
        'numpy==2.5.5; python_version >= "3.12"',
        "highspy==1.16.1",
    ]


def test_historical_run_keeps_the_recorded_solver_version() -> None:
    run = json.loads(read("src", "bridgeplan", "measured.json"))["full"]["run"]
    assert (run["numpy"], run["highspy"]) == ("2.5.5", "1.16.0")


def test_site_data_uses_the_current_solver_pin() -> None:
    pins = re.findall(r"^highspy==([0-9.]+)$", read("constraints.txt"), re.MULTILINE)
    assert pins == [json.loads(read("site", "data.json"))["highspy"]]


def test_the_notices_name_every_pinned_version() -> None:
    pins = re.findall(r"==([\d.]+)", read("constraints.txt"))
    assert len(pins) == 3
    line = next(
        x for x in read("THIRD_PARTY_NOTICES.md").splitlines() if "constraints" in x
    )
    for version in pins:
        assert version in line


def test_every_documented_dev_install_uses_the_constraints_file() -> None:
    assert unpinned_installs(read("README.md")) == []
    assert "pip install" in read("README.md")


CHECK_STARTS = (
    "ruff ",
    "mypy ",
    "pytest ",
    "bridgeplan ",
    "python scripts/",
    "python benchmarks/",
    "node check.mjs",
)


def ci_checks(workflow: str) -> list[str]:
    lines = [
        x.strip().removeprefix("- ").removeprefix("run: ")
        for x in workflow.splitlines()
    ]
    found = [x for x in lines if x.startswith(CHECK_STARTS)]
    return ["node check.mjs" if x.startswith("node ") else x for x in found]


def test_the_readme_checks_list_names_every_ci_check() -> None:
    found = ci_checks(read(".github", "workflows", "ci.yml"))
    assert len(found) == 11
    part = read("README.md").split("## Checks\n")[1].split("\n## ")[0]
    listed = "\n".join(x for x in part.splitlines() if x.startswith("- "))
    for command in found:
        assert f"`{command}" in listed, command
    assert "the tests on Python 3.11 to 3.14" in part
    assert "runs on GitHub's hosted Ubuntu machines" in part


def test_the_spec_names_the_brute_force_size_the_property_test_draws() -> None:
    want = f"(up to {MAX_BRIDGES} bridges, {MAX_YEARS} years, 2 actions)"
    assert want in read("docs", "spec.md")


def test_no_design_doc_points_to_a_pull_request_by_order() -> None:
    names = sorted((ROOT / "docs").rglob("*.md"))
    assert len(names) > 25
    order = re.compile(r"\bPR \d|\b(this|next|later|evaluation) PR\b|\bthe PR that\b")
    for path in names:
        assert order.search(path.read_text(encoding="utf-8")) is None, path.name


def tracked() -> list[str]:
    found = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if found.returncode != 0:
        pytest.skip("not a git checkout")
    return found.stdout.splitlines()


def chunks(path: Path) -> list[str]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    names, spot = [], 8
    while spot < len(data):
        (length,) = struct.unpack(">I", data[spot : spot + 4])
        names.append(data[spot + 4 : spot + 8].decode("ascii"))
        spot += 12 + length
    return names


def test_the_version_is_the_same_everywhere() -> None:
    with (ROOT / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", bridgeplan.__version__)
    assert project["version"] == bridgeplan.__version__
    heads = re.findall(r"^## (\S+)(.*)$", read("CHANGELOG.md"), re.M)
    assert heads[0][0] == bridgeplan.__version__
    assert not project["description"].startswith("Planned")
    assert project["license"] == "LicenseRef-Proprietary"
    assert project["license-files"] == ["LICENSE"]
    assert not any("License" in c for c in project.get("classifiers", []))


def test_the_readme_has_the_exact_license_and_contribution_lines() -> None:
    text = read("README.md")
    assert f"## License\n\n{LICENSE_TEXT}\n" in text
    assert "Outside code contributions are not accepted." in text
    assert "Bug reports by issue are fine." in text
    assert outputs.DISCLAIMER in text
    low = text.lower()
    for word in ("open source", "open-source", "contributions welcome", "hire"):
        assert word not in low
    assert "shields.io" not in low and "badge" not in low
    assert not (ROOT / "CONTRIBUTING.md").exists()


def test_security_file_names_two_private_ways_and_no_mail_or_phone() -> None:
    text = read("SECURITY.md")
    assert "private security advisory" in text
    assert "https://www.linkedin.com/in/mstuzunkan" in text
    assert "@" not in text.replace("=, +, - or @", "")
    assert not re.search(r"\d{3}[-. ]\d{3}[-. ]\d{4}", text)


def test_issue_templates_have_their_front_matter() -> None:
    folder = ROOT / ".github" / "ISSUE_TEMPLATE"
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["bug_report.md", "config.yml", "question.md"]
    for name in ("bug_report.md", "question.md"):
        text = (folder / name).read_text(encoding="utf-8")
        head = text.split("---\n")[1]
        assert re.search(r"^name: \S", head, re.M)
        assert re.search(r"^about: \S", head, re.M)
    config = (folder / "config.yml").read_text(encoding="utf-8")
    assert "blank_issues_enabled: false" in config
    assert "/security/advisories/new" in config


def test_screenshots_are_two_small_png_files_without_metadata() -> None:
    shots = sorted(p.name for p in SHOTS.iterdir())
    assert shots == ["demo-desktop.png", "demo-phone.png"]
    for name in shots:
        path = SHOTS / name
        assert 10_000 < path.stat().st_size < MAX_SHOT_BYTES
        found = chunks(path)
        assert found[0] == "IHDR" and found[-1] == "IEND"
        assert set(found) <= PLAIN_CHUNKS
        assert f"docs/screenshots/{name}" in read("README.md")


def test_no_other_image_files_are_tracked() -> None:
    files = tracked()
    assert len(files) > 100
    png = [f for f in files if f.lower().endswith(".png")]
    assert png == [
        "docs/screenshots/demo-desktop.png",
        "docs/screenshots/demo-phone.png",
    ]
    assert [f for f in files if f.lower().endswith(IMAGE_TYPES)] == []


@pytest.mark.parametrize("mark", ["​", "﻿", "⁠"])
def test_a_hidden_first_character_is_escaped_too(mark: str) -> None:
    assert outputs.csv_cell(mark + "=1+1") == "'" + mark + "=1+1"
    assert outputs.csv_cell(" =1+1") == "' =1+1"
    assert "zero-width character" in read("README.md")
    assert "zero-width character" in read("SECURITY.md")


def test_known_limit_a_hard_linked_output_is_written_in_place(tmp_path: Path) -> None:
    out = tmp_path / "plan"
    out.mkdir()
    other = tmp_path / "other.csv"
    other.write_text("keep me", encoding="utf-8")
    os.link(other, out / "plan.csv")
    outputs.write_analysis(out, hand_result())
    assert other.read_text(encoding="utf-8").startswith("state,structure,")
    assert other.samefile(out / "plan.csv")
    assert "hard link" in read("README.md")
    assert "hard link" in read("SECURITY.md")


def test_known_limit_the_quick_benchmark_ignores_samples() -> None:
    args = bench.build_parser().parse_args(["--quick", "--samples", "1", "5"])
    assert bench.percents(args) == [bench.QUICK_PERCENT]
    assert bench.check_args(args) is None
    assert "`--quick` ignores `--samples`" in read("README.md")


def test_every_adr_is_in_the_index_and_the_readme_links_the_index() -> None:
    folder = ROOT / "docs" / "adr"
    names = sorted(p.name for p in folder.glob("0*.md"))
    index = (folder / "README.md").read_text(encoding="utf-8")
    assert len(names) == int(names[-1][:4])
    for name in names:
        assert f"]({name})" in index
    assert "(docs/adr/README.md)" in read("README.md")
