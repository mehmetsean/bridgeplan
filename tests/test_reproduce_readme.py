import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from bridgeplan import fetch, full_run, measured, options

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def load() -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "reproduce_readme", SCRIPTS / "reproduce_readme.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load()


def scores(n: int, x: float) -> dict[str, Any]:
    return {
        "n": n,
        "log_loss": x,
        "rps": x / 10,
        "brier": x / 2,
        "accuracy": 1 - x,
        "within_one": 0.99,
    }


BASE = ("persistence", "empirical")
CHAIN = ("pooled", "cohort")


def pair(
    names: tuple[str, str], n: int, a: float, b: float, n_all: int = 0, more: float = 0
) -> dict[str, Any]:
    return {
        name: {"main": scores(n, x), "with_work": scores(n_all, x + more)}
        for name, x in zip(names, (a, b), strict=True)
    }


def box(estimate: float, lower: float, upper: float) -> dict[str, float]:
    return {"estimate": estimate, "lower": lower, "upper": upper}


def method(avoided: float, share: float) -> dict[str, Any]:
    return {"avoided": box(avoided, 0.0, 0.0), "share_year10": share}


GREEDY_NOTE = (
    "The solver reports 0 branch nodes at every budget level, and the MILP plan"
    " has the same stored figures as the greedy start plan (the greedy ratio"
    " rule). The two plans are not compared option by option."
)


def at_the_greedy_start() -> dict[str, Any]:
    full = hand_full()
    for level in full["plan"]["levels"].values():
        level["solver"]["nodes"] = 0
        level["methods"]["milp"] = dict(level["methods"]["greedy_ratio"])
    return full


def test_plans_block_says_when_the_plan_is_the_greedy_start() -> None:
    lines = script.plans_block(at_the_greedy_start())
    assert lines[-2:] == ["", GREEDY_NOTE]


@pytest.mark.parametrize("change", ["nodes", "figure"])
def test_plans_block_lists_the_nodes_when_a_level_differs(change: str) -> None:
    full = at_the_greedy_start()
    level = full["plan"]["levels"]["1"]
    if change == "nodes":
        level["solver"]["nodes"] = 1200
    else:
        level["methods"]["milp"]["share_year10"] = 0.139
    lines = script.plans_block(full)
    want = "1,200" if change == "nodes" else "0"
    assert lines[-1] == f"Solver branch nodes by budget level: 0.5: 0, 1: {want}."
    assert GREEDY_NOTE not in lines


def test_headline_block_holds_the_hand_values() -> None:
    assert script.headline_block(hand_full()) == [
        "In the 2023 to 2025 holdout window of the full run, on a 10 percent hash"
        " sample of bridges, the cohort Markov chain has a log loss of 0.4400,"
        " against 0.5000 for persistence and 0.4800 for the per-gap empirical"
        " matrices (lower is better; transitions with a work flag, 5.1 percent of the"
        " test transitions, are left out)."
    ]


def hand_full() -> dict[str, Any]:
    vs = {
        "persistence": {
            "cohort": {
                "log_loss": box(-0.06, -0.08, -0.04),
                "rps": box(-0.006, -0.008, -0.004),
                "accuracy": box(0.01, 0.005, 0.015),
            }
        },
        "empirical": {
            "cohort": {
                "log_loss": box(-0.04, -0.05, -0.03),
                "rps": box(-0.004, -0.005, -0.003),
                "accuracy": box(0.0, -0.01, 0.01),
            }
        },
    }
    counts_22 = {"n_test": 1300, "n_work": 66, "work_share": 0.05077}
    counts_16 = {"n_test": 1500, "n_work": 30, "work_share": 0.02}
    row = {
        "n": 5000,
        "n_poor": 150,
        "mean_pof": 0.04,
        "poor_rate": 0.03,
        "brier": 0.028,
        "auc": 0.861,
        "capture_pof": 0.45,
        "capture_rating": 0.4,
    }
    empty = {
        "n": 5200,
        "n_poor": 160,
        "mean_pof": 0.041,
        "poor_rate": 0.0308,
        "brier": 0.029,
        "auc": None,
        "capture_pof": None,
        "capture_rating": None,
    }
    return {
        "settings": {"origins": [2016, 2022], "draws": 1000},
        "inputs": {
            "sample": 0.1,
            "plan_sample": 0.05,
            "years": list(range(2000, 2026)),
            "zip_bytes": 1_360_000_000,
        },
        "panel": {"rows": 877488, "bridges": 62000},
        "baselines": {
            "windows": {
                "2016": {"counts": counts_16, "models": pair(BASE, 1400, 0.6, 0.58)},
                "2022": {
                    "counts": counts_22,
                    "models": pair(BASE, 1234, 0.5, 0.48, 1300, 0.2),
                },
            },
            "sensitivity": {
                "any_rise": {"2022": {"models": pair(BASE, 1200, 0.51, 0.49)}},
                "items_only": {"2022": {"models": pair(BASE, 1250, 0.52, 0.5)}},
            },
        },
        "chain": {
            "windows": {
                "2016": {"models": pair(CHAIN, 1400, 0.56, 0.54)},
                "2022": {
                    "models": pair(CHAIN, 1234, 0.46, 0.44, 1300, 0.2),
                    "bootstrap": {"vs": vs},
                },
            },
            "sensitivity": {
                "any_rise": {"2022": {"models": pair(CHAIN, 1200, 0.47, 0.45)}},
                "items_only": {"2022": {"models": pair(CHAIN, 1250, 0.469, 0.46)}},
            },
            "multistep": {"2016": {"rows": {"no_work": row, "all": empty}}},
        },
        "plan": {
            "start_year": 2026,
            "bridges": 31000,
            "time_limit": 300.0,
            "gap": 0.0001,
            "levels": {
                "0.5": {
                    "yearly_budget": 1234567.4,
                    "solver": {
                        "status": "time_limit",
                        "step": "fix_and_solve",
                        "gap": 0.0012,
                        "nodes": 7,
                    },
                    "methods": {
                        "do_nothing": method(0.0, 0.14),
                        "worst_first": method(150.0, 0.12),
                        "worst_first_menu": method(180.0, 0.11),
                        "greedy_ratio": method(199.0, 0.101),
                        "milp": method(200.0, 0.1),
                    },
                },
                "1": {
                    "yearly_budget": 2469134.8,
                    "solver": {
                        "status": "optimal",
                        "step": "milp_optimal",
                        "gap": None,
                        "nodes": 0,
                    },
                    "methods": {
                        "do_nothing": method(0.0, 0.14),
                        "worst_first": method(0.0, 0.14),
                        "worst_first_menu": method(0.0, 0.14),
                        "greedy_ratio": method(0.0, 0.14),
                        "milp": method(0.0, 0.14),
                    },
                },
            },
        },
        "run": {
            "seconds": {
                "checks": 120.4,
                "panels": 600.0,
                "evaluate": 1500.0,
                "plan": 900.0,
                "total": 3120.4,
            },
            "peak_rss_bytes": 1_234_000_000,
            "machine": "Darwin arm64, 10 cores",
            "python": "3.13.1",
            "numpy": "2.5.5",
            "highspy": "1.16.0",
        },
    }


README = """# demo

Version 1.2.3 needs Python 3.11 and covers 2000 to 2025. See [a](docs/a.md).

<!-- numbers:headline -->
<!-- /numbers:headline -->

<!-- numbers:run -->
<!-- /numbers:run -->

<!-- numbers:forecasts -->
<!-- /numbers:forecasts -->

<!-- numbers:multistep -->
<!-- /numbers:multistep -->

<!-- numbers:plans -->
old text 99
<!-- /numbers:plans -->

<!-- numbers:examples -->
<!-- /numbers:examples -->
"""


def make_root(folder: Path, full: dict[str, Any] | None = None) -> Path:
    (folder / "src" / "bridgeplan").mkdir(parents=True)
    (folder / "examples").mkdir()
    (folder / "docs").mkdir()
    (folder / ".github" / "workflows").mkdir(parents=True)
    data = {"schema": 1, "ci": {}, "full": hand_full() if full is None else full}
    (folder / "src" / "bridgeplan" / "measured.json").write_text(
        json.dumps(data), encoding="ascii"
    )
    manifest = {"sample": 0.0025, "rows": 22417, "bridges": 2272}
    (folder / "examples" / "manifest.json").write_text(
        json.dumps(manifest), encoding="ascii"
    )
    (folder / "pyproject.toml").write_text(
        '[project]\nversion = "1.2.3"\nrequires-python = ">=3.11"\n', encoding="utf-8"
    )
    (folder / ".github" / "workflows" / "ci.yml").write_text(
        "- run: pytest --cov-fail-under=100\n", encoding="utf-8"
    )
    (folder / "docs" / "a.md").write_text("a\n", encoding="utf-8")
    (folder / "README.md").write_text(README, encoding="utf-8")
    return folder


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(Path("repo"))


def test_small_helpers() -> None:
    assert script.num(None, ".2f") == "n/a"
    assert script.num(0.125, ".2f") == "0.12"
    assert (script.percent(0.1), script.percent(0.05)) == ("10", "5")
    assert script.percent(0.0025) == "0.25"
    assert script.window(2022) == "2023 to 2025"
    assert script.window("2016") == "2017 to 2019"
    assert script.share(150.0, 200.0) == "0.7500"
    assert script.share(1.0, 0.0) == "n/a"
    assert script.spread(box(0.5, 0.25, 1.0), ".2f") == "0.50 (0.25 to 1.00)"
    assert script.table(["a", "b"], [["1", "2"]]) == [
        "| a | b |",
        "|---|---|",
        "| 1 | 2 |",
    ]


def test_run_block_holds_the_hand_values() -> None:
    assert script.run_block(hand_full()) == [
        "- Settings: evaluation on a 10 percent hash sample, plans on a 5 percent"
        " hash sample at budget levels 0.5, 1, files for 2000 to 2025.",
        "- Wall time: 52 minutes (120 seconds for the hash check and the layout"
        " gate, 600 for the panel builds, 1,500 for the evaluation and 900 for the"
        " plans).",
        "- Peak memory: 1.23 GB.",
        "- Disk: the 26 zips take 1.36 GB. The run reads them as streams and"
        " writes only measured.json.",
        "- Machine: Darwin arm64, 10 cores, Python 3.13.1, numpy 2.5.5, highspy"
        " 1.16.0.",
    ]


def test_forecasts_block_holds_the_hand_values() -> None:
    lines = script.forecasts_block(hand_full())
    assert lines[0] == (
        "Window 2023 to 2025, fitted on files up to 2022, on a 10 percent hash"
        " sample of bridges (877,488 inspections of 62,000 bridges). The window has"
        " 1,300 test transitions. 66 of them (5.1 percent) carry a work flag and"
        " are left out of the main rows."
    )
    assert lines[2:8] == [
        "| Model | Transitions | Log loss | RPS | Brier | Accuracy | Within one |",
        "|---|---|---|---|---|---|---|",
        "| Persistence | 1,234 | 0.5000 | 0.05000 | 0.2500 | 0.5000 | 0.9900 |",
        "| Per-gap empirical | 1,234 | 0.4800 | 0.04800 | 0.2400 | 0.5200 | 0.9900 |",
        "| Pooled chain | 1,234 | 0.4600 | 0.04600 | 0.2300 | 0.5400 | 0.9900 |",
        "| Cohort chain | 1,234 | 0.4400 | 0.04400 | 0.2200 | 0.5600 | 0.9900 |",
    ]
    assert "(1,000 draws)" in lines[9]
    assert lines[11:15] == [
        "| Cohort chain minus | Log loss | RPS | Accuracy |",
        "|---|---|---|---|",
        "| Persistence | -0.0600 (-0.0800 to -0.0400) |"
        " -0.00600 (-0.00800 to -0.00400) | 0.0100 (0.0050 to 0.0150) |",
        "| Per-gap empirical | -0.0400 (-0.0500 to -0.0300) |"
        " -0.00400 (-0.00500 to -0.00300) | 0.0000 (-0.0100 to 0.0100) |",
    ]
    assert lines[16] == "Log loss in every window:"
    assert lines[18:22] == [
        "| Window | Persistence | Per-gap empirical | Pooled chain | Cohort chain |"
        " Work flag share, percent |",
        "|---|---|---|---|---|---|",
        "| 2017 to 2019 | 0.6000 | 0.5800 | 0.5600 | 0.5400 | 2.0 |",
        "| 2023 to 2025 | 0.5000 | 0.4800 | 0.4600 | 0.4400 | 5.1 |",
    ]
    assert lines[23] == "Log loss in window 2023 to 2025 under each work flag rule:"
    assert lines[25:] == [
        "| Transitions left out | Scored | Persistence | Per-gap empirical |"
        " Pooled chain | Cohort chain |",
        "|---|---|---|---|---|---|",
        "| Rise of 2 or more, or Item 27 or 106 changed (main rows) | 1,234 |"
        " 0.5000 | 0.4800 | 0.4600 | 0.4400 |",
        "| Any rise, or Item 27 or 106 changed | 1,200 | 0.5100 | 0.4900 | 0.4700 |"
        " 0.4500 |",
        "| Item 27 or 106 changed only | 1,250 | 0.5200 | 0.5000 | 0.4690 | 0.4600 |",
        "| No transitions left out | 1,300 | 0.7000 | 0.6800 | 0.6600 | 0.6400 |",
    ]


def test_multistep_block_shows_an_empty_value_as_na() -> None:
    assert script.multistep_block(hand_full()) == [
        "| Origin | Row | Bridges | Became poor | Mean forecast | Observed rate |"
        " Brier | AUC | Found by forecast | Found by rating |",
        "|---|---|---|---|---|---|---|---|---|---|",
        "| 2016 | No work between | 5,000 | 150 | 0.0400 | 0.0300 | 0.0280 | 0.861 |"
        " 0.450 | 0.400 |",
        "| 2016 | All bridges | 5,200 | 160 | 0.0410 | 0.0308 | 0.0290 | n/a | n/a |"
        " n/a |",
    ]


def test_plans_block_holds_the_hand_values() -> None:
    lines = script.plans_block(hand_full())
    assert lines[0] == (
        "Plan sample: 5 percent of bridges by hash, 31,000 bridges still in the"
        " 2025 file, plan years 2026 to 2035, MILP time limit 300 seconds, relative"
        " gap 0.0001. The value of a plan is the expected poor deck area-years it"
        " avoids under the fitted model."
    )
    assert lines[2:6] == [
        "| Budget level | Yearly budget, USD | Solver status and step | Gap |"
        " Worst-first | Worst-first-menu | Greedy ratio |",
        "|---|---|---|---|---|---|---|",
        "| 0.5 | 1,234,567 | time_limit, fix_and_solve | 0.0012 | 0.7500 | 0.9000 |"
        " 0.9950 |",
        "| 1 | 2,469,135 | optimal, milp_optimal | n/a | n/a | n/a | n/a |",
    ]
    assert lines[7].endswith("condition in plan year 10:")
    assert lines[13:] == [
        "",
        "Solver branch nodes by budget level: 0.5: 7, 1: 0.",
    ]
    assert lines[9:13] == [
        "| Budget level | No work | Worst-first | Worst-first-menu | Greedy ratio |"
        " MILP |",
        "|---|---|---|---|---|---|",
        "| 0.5 | 0.1400 | 0.1200 | 0.1100 | 0.1010 | 0.1000 |",
        "| 1 | 0.1400 | 0.1400 | 0.1400 | 0.1400 | 0.1400 |",
    ]


def test_examples_block_reads_the_manifest() -> None:
    manifest = {"sample": 0.0025, "rows": 22417, "bridges": 2272}
    assert script.examples_block(manifest) == [
        "`examples/` holds a 0.25 percent hash sample: 22,417 routine inspections"
        " of 2,272 bridges. Numbers made from it are regression values for the"
        " tests, not results."
    ]


def test_write_fills_every_block_and_check_then_passes(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--root", str(root)]
    assert script.main(["--check", *args]) == 1
    err = capsys.readouterr().err
    assert "reproduce_readme: the block plans differs from measured.json\n" in err
    assert "the block run differs" in err
    assert err.endswith("reproduce_readme.py write, then read the diff\n")
    assert script.main(["write", *args]) == 0
    assert capsys.readouterr().out == "wrote repo/README.md\n"
    text = (root / "README.md").read_text(encoding="utf-8")
    assert "old text 99" not in text
    assert "<!-- numbers:run -->\n- Settings: evaluation on a 10 percent" in text
    assert "- Peak memory: 1.23 GB.\n" in text
    assert " highspy 1.16.0.\n<!-- /numbers:run -->\n" in text
    assert "| 0.5 | 0.1400 | 0.1200 | 0.1100 | 0.1010 | 0.1000 |\n" in text
    assert "22,417 routine inspections" in text
    assert text.startswith("# demo\n\nVersion 1.2.3 needs Python 3.11 and covers")
    assert script.main(["--check", *args]) == 0
    assert capsys.readouterr().out == "README.md matches measured.json\n"
    assert script.main(["write", *args]) == 0
    assert (root / "README.md").read_text(encoding="utf-8") == text


def test_check_fails_when_measured_json_moves(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--root", str(root)]
    script.main(["write", *args])
    full = hand_full()
    full["run"]["peak_rss_bytes"] = 1_244_000_000
    path = root / "src" / "bridgeplan" / "measured.json"
    path.write_text(json.dumps({"ci": {}, "full": full}), encoding="ascii")
    capsys.readouterr()
    assert script.main(["--check", *args]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "reproduce_readme: the block run differs from measured.json"
    assert len(err) == 2


def test_stray_numbers_and_links_are_reported(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--root", str(root)]
    script.main(["write", *args])
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    extra = "\nIt is 37 percent faster, see [b](docs/b.md), [up](../x.md),"
    extra += " [web](https://example.org/9) and [top](#demo).\n"
    readme.write_text(text + extra, encoding="utf-8")
    capsys.readouterr()
    assert script.main(["--check", *args]) == 1
    assert capsys.readouterr().err.splitlines()[:-1] == [
        "reproduce_readme: the number 37 is outside the blocks and not pinned",
        "reproduce_readme: the link ../x.md points to no file",
        "reproduce_readme: the link docs/b.md points to no file",
    ]


def test_only_the_listed_names_hide_their_digits() -> None:
    text = "the sha256, arm64, x86 and x86_64 names and 37 percent and 1,055"
    assert script.stray_numbers(text, {}) == [
        "the number 1,055 is outside the blocks and not pinned",
        "the number 37 is outside the blocks and not pinned",
    ]


def test_a_number_next_to_a_letter_is_still_a_number() -> None:
    text = "2GB, 7x, 105x, v3, sha2567 and 10 fold"
    allowed = {"10": "a pin"}
    assert script.stray_numbers(text, allowed) == [
        "the number 105 is outside the blocks and not pinned",
        "the number 2 is outside the blocks and not pinned",
        "the number 2567 is outside the blocks and not pinned",
        "the number 3 is outside the blocks and not pinned",
        "the number 7 is outside the blocks and not pinned",
    ]


def test_pins_come_from_the_repo_files(root: Path) -> None:
    got = script.pins(root)
    assert got["1.2.3"] == "the version in pyproject.toml"
    assert got["3.11"] == "requires-python in pyproject.toml"
    assert got["100"] == "the coverage gate in ci.yml"
    assert got[str(fetch.FIRST_YEAR)] == "fetch.FIRST_YEAR"
    assert got[str(fetch.LAST_YEAR)] == "fetch.LAST_YEAR"
    assert str(options.PLAN_YEARS) in got
    assert (fetch.FIRST_YEAR, fetch.LAST_YEAR, options.PLAN_YEARS) == (2000, 2025, 10)
    assert got["10"] and got["5"] and got["0.25"] and got["300"]
    assert (full_run.FULL_SAMPLE, full_run.PLAN_SAMPLE) == (0.10, 0.05)
    assert measured.EXAMPLES_SAMPLE == 0.0025
    assert set(script.LOCAL) <= set(got)
    assert len(got) == 11


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("pyproject.toml", "[project\n", "pyproject.toml has another layout: "),
        ("pyproject.toml", "[tool]\nx = 1\n", "pyproject.toml has another layout: "),
        (
            "pyproject.toml",
            '[project]\nversion = "1"\n',
            "pyproject.toml has another layout: ",
        ),
        (".github/workflows/ci.yml", "x\n", "ci.yml has no --cov-fail-under value"),
        (
            "examples/manifest.json",
            "{bad",
            "repo/examples/manifest.json is not readable: ",
        ),
        (
            "examples/manifest.json",
            "[1]",
            "repo/examples/manifest.json is not a JSON object",
        ),
        (
            "examples/manifest.json",
            '{"sample": 0.1}',
            "measured.json or the manifest has another layout: KeyError('rows')",
        ),
        (
            "src/bridgeplan/measured.json",
            '{"ci": {}}',
            "repo/src/bridgeplan/measured.json has no full block."
            " Run bridgeplan reproduce --write.",
        ),
        (
            "src/bridgeplan/measured.json",
            '{"full": {"run": 3, "inputs": {}}}',
            "measured.json or the manifest has another layout: TypeError(",
        ),
        (
            "README.md",
            "<!-- numbers:run -->\n",
            "README.md has a number block mark without its pair",
        ),
        (
            "README.md",
            "<!-- numbers:run -->\n<!-- /numbers:run -->\n",
            "README.md has the blocks ['run'], expected ['examples', 'forecasts',"
            " 'headline', 'multistep', 'plans', 'run']",
        ),
    ],
)
def test_broken_inputs_give_a_clean_error(
    name: str, text: str, message: str, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / name).write_text(text, encoding="utf-8")
    assert script.main(["--check", "--root", str(root)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("reproduce_readme: " + message)
    assert len(err.splitlines()) == 1


def test_a_missing_or_binary_readme_is_a_clean_error(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "README.md").write_bytes(b"\xff\xfe")
    assert script.main(["write", "--root", str(root)]) == 1
    assert capsys.readouterr().err.startswith("reproduce_readme: ")
    (root / "README.md").unlink()
    assert script.main(["--check", "--root", str(root)]) == 1
    assert "README.md" in capsys.readouterr().err


def test_no_command_is_a_usage_error(root: Path) -> None:
    with pytest.raises(SystemExit) as e:
        script.main(["--root", str(root)])
    assert e.value.code == 2


def test_the_committed_readme_matches_and_every_number_is_guarded() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    made, allowed = script.render(ROOT), script.pins(ROOT)
    assert script.check_text(text, made, allowed, ROOT) == []
    spots = list(script.NUMBER.finditer(text))
    assert len(spots) > 100
    missed = []
    for m in spots:
        changed = text[: m.end()] + "7" + text[m.end() :]
        try:
            found = script.check_text(changed, made, allowed, ROOT)
        except script.ReadmeError:
            continue
        if not found:
            missed.append((m.group(), text.count("\n", 0, m.start()) + 1))
    assert missed == []


def test_every_readme_block_is_generated_and_named_once() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    names = [m.group(1) for m in script.BLOCK.finditer(text)]
    assert sorted(names) == [
        "examples",
        "forecasts",
        "headline",
        "multistep",
        "plans",
        "run",
    ]
    assert re.search(r"python scripts/reproduce_readme\.py --check", text)


def digit_runs(text: str) -> list[int]:
    """End of each run of digits, found without a regex."""
    ends = []
    for i, c in enumerate(text):
        if c.isdigit() and (i + 1 == len(text) or not text[i + 1].isdigit()):
            ends.append(i + 1)
    return ends


def in_a_name(text: str, end: int) -> bool:
    start = end
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        start -= 1
    stop = end
    while stop < len(text) and (text[stop].isalnum() or text[stop] == "_"):
        stop += 1
    return text[start:stop] in ("sha256", "arm64", "x86", "x86_64")


def test_every_run_of_digits_in_the_readme_is_guarded() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    made, allowed = script.render(ROOT), script.pins(ROOT)
    ends = [e for e in digit_runs(text) if not in_a_name(text, e)]
    assert len(ends) > 100
    missed = []
    for end in ends:
        for extra in ("7", "1x"):
            changed = text[:end] + extra + text[end:]
            try:
                found = script.check_text(changed, made, allowed, ROOT)
            except script.ReadmeError:
                continue
            if not found:
                missed.append((extra, text.count("\n", 0, end) + 1))
    assert missed == []


def test_write_and_check_together_is_a_usage_error(root: Path) -> None:
    with pytest.raises(SystemExit) as e:
        script.main(["write", "--check", "--root", str(root)])
    assert e.value.code == 2


def test_write_replaces_the_readme_through_a_temporary_file(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    part = root / "README.md.part"
    part.symlink_to(root / "elsewhere.md")
    before = (root / "README.md").read_text(encoding="utf-8")
    assert script.main(["write", "--root", str(root)]) == 1
    assert capsys.readouterr().err.startswith("reproduce_readme: ")
    assert (root / "README.md").read_text(encoding="utf-8") == before
    assert not (root / "elsewhere.md").exists()
    part.unlink()
    assert script.main(["write", "--root", str(root)]) == 0
    assert not part.exists()
