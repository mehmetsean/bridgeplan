"""Fill or check the number blocks of README.md.

Usage:
  python scripts/reproduce_readme.py write [--root PATH]
  python scripts/reproduce_readme.py --check [--root PATH]

The blocks between "<!-- numbers:NAME -->" and "<!-- /numbers:NAME -->" are
made from the full block of src/bridgeplan/measured.json (written by
`bridgeplan reproduce --write`) and from examples/manifest.json. A number
outside the blocks is only checked to be one of the pins below, which are read
from the code, pyproject.toml and the CI workflow, or are fixed in LOCAL. Any
run of digits outside inline link targets counts as a number, also next to a letter,
except in the names in NAMES. --check fails
when a block differs, when a number is not pinned and when a relative link
points to a file that does not exist. It reads committed files only, so it
needs no download. write replaces README.md through a temporary file.
"""

import argparse
import json
import os
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bridgeplan import evaluate, fetch, full_run, measured, options
from bridgeplan.assumptions import load_assumptions
from bridgeplan.safe_text import shown

BLOCK = re.compile(r"<!-- numbers:([a-z]+) -->\n(.*?)<!-- /numbers:\1 -->\n", re.S)
MARK = re.compile(r"<!-- /?numbers:[^>]*-->")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NAMES = re.compile(r"\b(?:sha256|arm64|x86_64|x86)\b")
LINK = re.compile(r"\]\(([^)\s]+)\)")
MODELS = (
    ("persistence", "Persistence"),
    ("empirical", "Per-gap empirical"),
    ("pooled", "Pooled chain"),
    ("cohort", "Cohort chain"),
)
BASELINES = ("worst_first", "worst_first_menu", "greedy_ratio")
RULES = (
    ("main", "main", "Rise of 2 or more, or Item 27 or 106 changed (main rows)"),
    ("any_rise", "main", "Any rise, or Item 27 or 106 changed"),
    ("items_only", "main", "Item 27 or 106 changed only"),
    ("main", "with_work", "No transitions left out"),
)
LOCAL = {
    "127.0.0.1": "the local address of the demo server",
    "8000": "the local port of the demo server",
}


class ReadmeError(Exception):
    pass


def num(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def percent(rate: float) -> str:
    return format(100 * rate, "g")


def window(origin: int | str) -> str:
    return f"{int(origin) + 1} to {int(origin) + evaluate.HORIZON}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def window_models(full: dict[str, Any], origin: str) -> dict[str, Any]:
    base = full["baselines"]["windows"][origin]["models"]
    return {**base, **full["chain"]["windows"][origin]["models"]}


def rule_models(full: dict[str, Any], rule: str, origin: str) -> dict[str, Any]:
    if rule == "main":
        return window_models(full, origin)
    base = full["baselines"]["sensitivity"][rule][origin]["models"]
    return {**base, **full["chain"]["sensitivity"][rule][origin]["models"]}


def spread(box: dict[str, float], spec: str) -> str:
    low, high = format(box["lower"], spec), format(box["upper"], spec)
    return f"{format(box['estimate'], spec)} ({low} to {high})"


def forecasts_block(full: dict[str, Any]) -> list[str]:
    origin = str(max(full["settings"]["origins"]))
    counts = full["baselines"]["windows"][origin]["counts"]
    models = window_models(full, origin)
    sample = percent(full["inputs"]["sample"])
    lines = [
        f"Window {window(origin)}, fitted on files up to {origin}, on a {sample}"
        f" percent hash sample of bridges ({full['panel']['rows']:,} inspections of"
        f" {full['panel']['bridges']:,} bridges). The window has"
        f" {counts['n_test']:,} test transitions. {counts['n_work']:,} of them"
        f" ({100 * counts['work_share']:.1f} percent) carry a work flag and are left"
        " out of the main rows.",
        "",
    ]
    rows = []
    for key, label in MODELS:
        m = models[key]["main"]
        rows.append(
            [
                label,
                f"{m['n']:,}",
                f"{m['log_loss']:.4f}",
                f"{m['rps']:.5f}",
                f"{m['brier']:.4f}",
                f"{m['accuracy']:.4f}",
                f"{m['within_one']:.4f}",
            ]
        )
    head = ["Model", "Transitions", "Log loss", "RPS", "Brier", "Accuracy"]
    lines += table([*head, "Within one"], rows)
    vs = full["chain"]["windows"][origin]["bootstrap"]["vs"]
    draws = full["settings"]["draws"]
    lines += [
        "",
        "Cohort chain minus each baseline on the same transitions, with a 95"
        f" percent bootstrap interval over bridges ({draws:,} draws). Below zero is"
        " better for log loss and RPS, above zero is better for accuracy.",
        "",
    ]
    rows = []
    for key, label in MODELS[:2]:
        d = vs[key]["cohort"]
        rows.append(
            [
                label,
                spread(d["log_loss"], ".4f"),
                spread(d["rps"], ".5f"),
                spread(d["accuracy"], ".4f"),
            ]
        )
    lines += table(["Cohort chain minus", "Log loss", "RPS", "Accuracy"], rows)
    lines += ["", "Log loss in every window:", ""]
    rows = []
    for o in sorted(full["baselines"]["windows"]):
        found = window_models(full, o)
        share = full["baselines"]["windows"][o]["counts"]["work_share"]
        scores = [f"{found[key]['main']['log_loss']:.4f}" for key, _ in MODELS]
        rows.append([window(o), *scores, f"{100 * share:.1f}"])
    names = [label for _, label in MODELS]
    lines += table(["Window", *names, "Work flag share, percent"], rows)
    lines += ["", f"Log loss in window {window(origin)} under each work flag rule:", ""]
    rows = []
    for rule, row, label in RULES:
        found = rule_models(full, rule, origin)
        n = found["cohort"][row]["n"]
        scores = [f"{found[key][row]['log_loss']:.4f}" for key, _ in MODELS]
        rows.append([label, f"{n:,}", *scores])
    lines += table(["Transitions left out", "Scored", *names], rows)
    return lines


def multistep_block(full: dict[str, Any]) -> list[str]:
    rows = []
    for origin, found in sorted(full["chain"]["multistep"].items()):
        for key, label in (("no_work", "No work between"), ("all", "All bridges")):
            r = found["rows"][key]
            rows.append(
                [
                    origin,
                    label,
                    f"{r['n']:,}",
                    f"{r['n_poor']:,}",
                    num(r["mean_pof"], ".4f"),
                    num(r["poor_rate"], ".4f"),
                    num(r["brier"], ".4f"),
                    num(r["auc"], ".3f"),
                    num(r["capture_pof"], ".3f"),
                    num(r["capture_rating"], ".3f"),
                ]
            )
    head = ["Origin", "Row", "Bridges", "Became poor", "Mean forecast"]
    head += ["Observed rate", "Brier", "AUC", "Found by forecast", "Found by rating"]
    return table(head, rows)


def share(value: float, best: float) -> str:
    return format(value / best, ".4f") if best > 0 else "n/a"


def plans_block(full: dict[str, Any]) -> list[str]:
    plan = full["plan"]
    start = plan["start_year"]
    lines = [
        f"Plan sample: {percent(full['inputs']['plan_sample'])} percent of bridges by"
        f" hash, {plan['bridges']:,} bridges still in the {start - 1} file, plan"
        f" years {start} to {start + options.PLAN_YEARS - 1}, MILP time limit"
        f" {plan['time_limit']:g} seconds, relative gap {plan['gap']:g}. The"
        " value of a plan is the expected poor deck area-years it avoids under"
        " the fitted model.",
        "",
    ]
    rows, later = [], []
    for name, level in plan["levels"].items():
        solver, methods = level["solver"], level["methods"]
        best = methods["milp"]["avoided"]["estimate"]
        rows.append(
            [
                name,
                f"{level['yearly_budget']:,.0f}",
                f"{solver['status']}, {solver['step']}",
                num(solver["gap"], ".4f"),
                *[share(methods[m]["avoided"]["estimate"], best) for m in BASELINES],
            ]
        )
        every = ("do_nothing", *BASELINES, "milp")
        later.append([name, *[f"{methods[m]['share_year10']:.4f}" for m in every]])
    head = ["Budget level", "Yearly budget, USD", "Solver status and step", "Gap"]
    names = ["Worst-first", "Worst-first-menu", "Greedy ratio"]
    lines += table([*head, *names], rows)
    lines += [
        "",
        "The three method columns give each baseline's value as a share of the"
        " MILP plan's value. The gap is the solver's relative gap between its"
        " plan and its upper bound. Expected share of deck area in poor"
        f" condition in plan year {options.PLAN_YEARS}:",
        "",
    ]
    lines += table(["Budget level", "No work", *names, "MILP"], later)
    return [*lines, "", nodes_line(plan["levels"])]


def nodes_line(levels: dict[str, Any]) -> str:
    if all(
        level["solver"]["nodes"] == 0
        and level["methods"]["milp"] == level["methods"]["greedy_ratio"]
        for level in levels.values()
    ):
        return (
            "The solver reports 0 branch nodes at every budget level, and the MILP"
            " plan has the same stored figures as the greedy start plan (the greedy"
            " ratio rule). The two plans are not compared option by option."
        )
    found = ", ".join(
        f"{name}: {level['solver']['nodes']:,}" for name, level in levels.items()
    )
    return f"Solver branch nodes by budget level: {found}."


def headline_block(full: dict[str, Any]) -> list[str]:
    origin = str(max(full["settings"]["origins"]))
    models = window_models(full, origin)
    loss = {key: f"{models[key]['main']['log_loss']:.4f}" for key, _ in MODELS}
    sample = percent(full["inputs"]["sample"])
    worked = full["baselines"]["windows"][origin]["counts"]["work_share"]
    return [
        f"In the {window(origin)} holdout window of the full run, on a {sample}"
        " percent hash sample of bridges, the cohort Markov chain has a log loss of"
        f" {loss['cohort']}, against {loss['persistence']} for persistence and"
        f" {loss['empirical']} for the per-gap empirical matrices (lower is better;"
        f" transitions with a work flag, {100 * worked:.1f} percent of the test"
        " transitions, are left out)."
    ]


def run_block(full: dict[str, Any]) -> list[str]:
    run, inputs = full["run"], full["inputs"]
    s = run["seconds"]
    levels = ", ".join(full["plan"]["levels"])
    return [
        f"- Settings: evaluation on a {percent(inputs['sample'])} percent hash"
        f" sample, plans on a {percent(inputs['plan_sample'])} percent hash sample"
        f" at budget levels {levels}, files for {inputs['years'][0]} to"
        f" {inputs['years'][-1]}.",
        f"- Wall time: {s['total'] / 60:.0f} minutes ({s['checks']:,.0f} seconds"
        f" for the hash check and the layout gate, {s['panels']:,.0f} for the panel"
        f" builds, {s['evaluate']:,.0f} for the evaluation and {s['plan']:,.0f} for"
        " the plans).",
        f"- Peak memory: {run['peak_rss_bytes'] / 1e9:.2f} GB.",
        f"- Disk: the {len(inputs['years'])} zips take"
        f" {inputs['zip_bytes'] / 1e9:.2f} GB. The run reads them as streams and"
        " writes only measured.json.",
        f"- Machine: {run['machine']}, Python {run['python']}, numpy"
        f" {run['numpy']}, highspy {run['highspy']}.",
    ]


def examples_block(manifest: dict[str, Any]) -> list[str]:
    return [
        f"`examples/` holds a {percent(manifest['sample'])} percent hash sample:"
        f" {manifest['rows']:,} routine inspections of {manifest['bridges']:,}"
        " bridges. Numbers made from it are regression values for the tests, not"
        " results."
    ]


def load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as e:
        raise ReadmeError(f"{shown(path)} is not readable: {shown(repr(e))}") from e
    if not isinstance(data, dict):
        raise ReadmeError(f"{shown(path)} is not a JSON object")
    return data


def render(root: Path) -> dict[str, str]:
    """The text of every block, from committed files."""
    path = root / "src" / "bridgeplan" / measured.JSON_NAME
    try:
        full = full_run.load_full(path)
    except measured.MeasuredError as e:
        raise ReadmeError(str(e)) from e
    manifest = load_json(root / "examples" / "manifest.json")
    try:
        blocks = {
            "run": run_block(full),
            "headline": headline_block(full),
            "forecasts": forecasts_block(full),
            "multistep": multistep_block(full),
            "plans": plans_block(full),
            "examples": examples_block(manifest),
        }
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise ReadmeError(
            f"measured.json or the manifest has another layout: {shown(repr(e))}"
        ) from e
    return {name: "\n".join(lines) + "\n" for name, lines in blocks.items()}


def fill(text: str, blocks: dict[str, str]) -> str:
    """The README with every block replaced. Names must match both ways."""
    found = [m.group(1) for m in BLOCK.finditer(text)]
    if len(MARK.findall(text)) != 2 * len(found):
        raise ReadmeError("README.md has a number block mark without its pair")
    if sorted(found) != sorted(blocks):
        raise ReadmeError(
            f"README.md has the blocks {sorted(found)}, expected {sorted(blocks)}"
        )

    def put(match: re.Match[str]) -> str:
        name = match.group(1)
        return f"<!-- numbers:{name} -->\n{blocks[name]}<!-- /numbers:{name} -->\n"

    return BLOCK.sub(put, text)


def pins(root: Path) -> dict[str, str]:
    """Numbers allowed outside the blocks, each with where it comes from."""
    try:
        with (root / "pyproject.toml").open("rb") as f:
            project = tomllib.load(f)["project"]
        version, python = project["version"], project["requires-python"]
    except (KeyError, TypeError, ValueError) as e:
        raise ReadmeError(f"pyproject.toml has another layout: {shown(repr(e))}") from e
    workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    cover = re.search(r"--cov-fail-under=(\d+)", workflow)
    if cover is None:
        raise ReadmeError("ci.yml has no --cov-fail-under value")
    ci_pythons = re.findall(r'"(3\.\d+)"', workflow)
    a = load_assumptions()
    out = {
        **{v: "a Python version in ci.yml" for v in ci_pythons},
        str(fetch.FIRST_YEAR): "fetch.FIRST_YEAR",
        str(fetch.LAST_YEAR): "fetch.LAST_YEAR",
        str(options.PLAN_YEARS): "options.PLAN_YEARS",
        str(version): "the version in pyproject.toml",
        str(python).removeprefix(">="): "requires-python in pyproject.toml",
        cover.group(1): "the coverage gate in ci.yml",
        percent(full_run.FULL_SAMPLE): "full_run.FULL_SAMPLE in percent",
        percent(full_run.PLAN_SAMPLE): "full_run.PLAN_SAMPLE in percent",
        format(a.time_limit, "g"): "the time_limit assumption",
        percent(measured.EXAMPLES_SAMPLE): "measured.EXAMPLES_SAMPLE in percent",
    }
    return {**out, **LOCAL}


def outside(text: str) -> str:
    """The README without the blocks, link targets and NAMES."""
    return NAMES.sub(" ", LINK.sub("]", BLOCK.sub("", text)))


def stray_numbers(text: str, allowed: dict[str, str]) -> list[str]:
    found = sorted({n for n in NUMBER.findall(outside(text)) if n not in allowed})
    return [
        f"the number {shown(n)} is outside the blocks and not pinned" for n in found
    ]


def broken_links(text: str, root: Path) -> list[str]:
    problems = []
    for target in sorted(set(LINK.findall(text))):
        if target.startswith(("https://", "#")):
            continue
        path = (root / target.split("#")[0]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.exists():
            problems.append(f"the link {shown(target)} points to no file")
    return problems


def check_text(
    text: str, made: dict[str, str], allowed: dict[str, str], root: Path
) -> list[str]:
    """Everything --check reports for a README text."""
    fill(text, made)
    problems = [
        f"the block {m.group(1)} differs from measured.json"
        for m in BLOCK.finditer(text)
        if m.group(2) != made[m.group(1)]
    ]
    return problems + stray_numbers(text, allowed) + broken_links(text, root)


def say(text: str) -> None:
    print(f"reproduce_readme: {shown(text, 400)}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reproduce_readme")
    parser.add_argument("command", nargs="?", choices=["write"])
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    readme = root / "README.md"
    if args.check == (args.command == "write"):
        parser.error("use write or --check")
    try:
        text = readme.read_text(encoding="utf-8")
        if args.check:
            problems = check_text(text, render(root), pins(root), root)
            for p in problems:
                say(p)
            if problems:
                say("run python scripts/reproduce_readme.py write, then read the diff")
                return 1
            print("README.md matches measured.json")
            return 0
        part = root / "README.md.part"
        if part.is_symlink():
            raise ReadmeError(f"{shown(part)} is a symbolic link. Remove it.")
        part.write_text(fill(text, render(root)), encoding="utf-8")
        os.replace(part, readme)
    except (ReadmeError, OSError, UnicodeDecodeError) as e:
        say(str(e))
        return 1
    print(f"wrote {shown(readme)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
