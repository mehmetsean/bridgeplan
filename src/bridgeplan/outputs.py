"""Output files of `bridgeplan plan`: csv, markdown, html and README.txt.

calibration.csv is not written. It is planned for `bridgeplan evaluate`.
"""

import csv
import html
import io
import math
import re
import unicodedata
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from bridgeplan.assumptions import NOTES, Assumptions
from bridgeplan.ladder import LadderResult
from bridgeplan.metrics_plan import PlanMetrics
from bridgeplan.options import PLAN_YEARS, REPLACE, Options
from bridgeplan.plan_intervals import PlanIntervals
from bridgeplan.safe_text import shown
from bridgeplan.types import BridgeKey

FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
FILE_NAMES = ("metrics.csv", "plan.csv", "analysis.md", "analysis.html")
README_NAME = "README.txt"
SOURCE_NOTE = (
    "Source: FHWA National Bridge Inventory, "
    "https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm, and FHWA Bridge Replacement "
    "Unit Costs 2025, https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm. "
    "No license text was found on these pages (see DATA.md in the bridgeplan "
    "repository). FHWA says the data may be corrected during the year and should "
    "not be used for route clearance. The notice below covers bridgeplan's own "
    "work, not FHWA's data."
)
HEURISTIC = (
    "The solver reached its time limit. The plan is a heuristic: the bridges the "
    "LP leaves whole were kept as the LP chose, except near ties, and the rest "
    "was solved as a MILP. It is feasible and never below the greedy plan. The "
    "gap is measured against an upper bound, not against a proven optimum."
)
NO_LP = (
    "The solver reached its time limit before the LP finished. The plan is the "
    "greedy plan or better, it is feasible, and no upper bound is known, so the "
    "dual bound and the gap are open."
)
NOTICE = (
    "All rights reserved. You may view the code and run it to evaluate it. "
    "Commercial use needs a paid license from Mehmet Tuzunkan: "
    "https://www.linkedin.com/in/mstuzunkan"
)
DISCLAIMER = (
    "Decision support only, not engineering, legal, tax, accounting, financial or "
    "assurance advice. Not a bridge inspection, safety assessment or load rating. "
    "No guarantee of compliance with any rule or of any result. Condition ratings "
    "are inspector judgments from visual inspections. Forecasts are statistical, "
    "are expected to be wrong for many single bridges, and rest on the assumptions "
    "shown. Do not use for route clearance. "
    "Not affiliated with or endorsed by FHWA or USDOT."
)
NOT_OWNER = (
    "Not owner data: the bridges are a national hash sample of the FHWA inventory, "
    "not any owner's network."
)
STATE_COST = (
    "The state average cost is an assumption: a bridge costs its deck area times "
    "the FHWA state unit cost for NHS or non-NHS bridges, an average and not a "
    "quote for that bridge."
)
UNITS = (
    "Avoided is in expected poor deck square-meter-years under the fitted model. "
    "Intervals are 95 percent bootstrap intervals over bridges, conditional on "
    "the fitted model and the plan."
)
CALIBRATION = (
    "calibration.csv is not written by this version. It is planned to come from "
    "bridgeplan evaluate (report module)."
)


class OutputError(Exception):
    pass


@dataclass(frozen=True)
class MethodRow:
    metrics: PlanMetrics
    intervals: PlanIntervals


@dataclass(frozen=True)
class AnalysisResult:
    assumptions: Assumptions
    fixed: tuple[tuple[str, str], ...]
    start_year: int
    budget_level: float
    yearly_budget: float
    keys: tuple[BridgeKey, ...]
    rows: tuple[MethodRow, ...]
    options: Options
    milp: LadderResult


def csv_cell(value: object) -> str:
    """Numbers stay numbers. Formula-like text gets a leading apostrophe."""
    if isinstance(value, bool | np.bool_):
        return str(int(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return repr(float(value))
    if not isinstance(value, str):
        raise TypeError(
            f"csv cell must be text or a number, got {type(value).__name__}"
        )
    plain = value.startswith(FORMULA_START) or _visible(value).startswith(FORMULA_START)
    return "'" + value if plain else value


def _visible(value: str) -> str:
    start = 0
    while start < len(value) and _hidden(value[start]):
        start += 1
    return value[start:]


def _hidden(char: str) -> bool:
    return char.isspace() or unicodedata.category(char) == "Cf"


def csv_text(header: list[str], rows: list[list[str | int | float]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([csv_cell(v) for v in row])
    return buffer.getvalue()


def metrics_csv(result: AnalysisResult) -> str:
    header = [
        "method",
        "avoided",
        "avoided_lower",
        "avoided_upper",
        "avoided_per_dollar",
        "per_dollar_lower",
        "per_dollar_upper",
        "treated_bridges",
        *[f"spend_year_{t}" for t in range(1, PLAN_YEARS + 1)],
        "poor_share_year_10",
        "poor_share_mean",
    ]
    rows: list[list[str | int | float]] = []
    for item in result.rows:
        m, i = item.metrics, item.intervals
        rows.append(
            [
                m.method,
                m.avoided,
                i.avoided.lower,
                i.avoided.upper,
                m.per_dollar,
                i.per_dollar.lower,
                i.per_dollar.upper,
                m.treated,
                *[float(v) for v in m.spend],
                m.share_year10,
                m.share_mean,
            ]
        )
    return csv_text(header, rows)


def plan_csv(result: AnalysisResult) -> str:
    o = result.options
    chosen = result.milp.plan.chosen
    chosen = chosen[np.lexsort((o.bridge[chosen], o.year[chosen]))]
    rows: list[list[str | int | float]] = []
    for r in chosen.tolist():
        key = result.keys[int(o.bridge[r])]
        action = "replace" if o.action[r] == REPLACE else "rehab"
        rows.append(
            [
                key.state,
                key.structure,
                action,
                int(o.year[r]),
                float(o.cost[r]),
                float(o.benefit[r]),
            ]
        )
    header = ["state", "structure", "action", "year", "cost", "benefit"]
    return csv_text(header, rows)


Table = tuple[list[str], list[list[str]]]


@dataclass(frozen=True)
class Section:
    title: str
    lines: tuple[str, ...]
    table: Table | None = None


def num(value: float) -> str:
    return format(value, ".6g")


def lp_bound_text(milp: LadderResult) -> str:
    return "n/a" if math.isnan(milp.lp_bound) else num(milp.lp_bound)


def fractional_text(milp: LadderResult) -> str:
    return "n/a" if math.isnan(milp.lp_bound) else str(milp.fractional)


def open_num(value: float) -> str:
    return "open" if math.isinf(value) else num(value)


def assumption_text(value: object) -> str:
    if isinstance(value, tuple):
        return ", ".join(num(float(v)) for v in value)
    return num(float(value)) if isinstance(value, float) else str(value)


def sections(result: AnalysisResult) -> list[Section]:
    a, milp = result.assumptions, result.milp
    first = result.start_year
    setup = (
        f"Plan years {first} to {first + PLAN_YEARS - 1}, "
        f"{len(result.keys)} bridges, budget level {num(result.budget_level)}, "
        f"yearly budget {num(result.yearly_budget)} USD."
    )
    facts: list[list[str]] = [
        ["solver status", milp.status],
        ["plan found", "yes" if milp.found else "no"],
        ["objective", num(milp.objective)],
        ["dual bound", open_num(milp.dual_bound)],
        ["gap", open_num(milp.gap)],
        ["nodes", str(milp.nodes)],
        ["time seconds", f"{num(milp.seconds)} (LP {num(milp.lp_seconds)})"],
        ["LP bound", lp_bound_text(milp)],
        ["fractional bridges F", fractional_text(milp)],
        ["options before pruning", str(milp.options_before)],
        ["options after pruning", str(milp.options_after_prune)],
        ["options after fixing", str(milp.options_after_fixing)],
        ["ladder step that finished", milp.step],
        ["heuristic", "yes" if milp.heuristic else "no"],
    ]
    note = NO_LP if milp.step == "incumbent" else HEURISTIC
    solver_lines = (note,) if milp.heuristic else ()
    rows = [
        [
            m.method,
            num(m.avoided),
            f"{num(i.avoided.lower)} to {num(i.avoided.upper)}",
            num(m.per_dollar),
            str(m.treated),
            num(m.share_year10),
            num(m.share_mean),
        ]
        for m, i in ((r.metrics, r.intervals) for r in result.rows)
    ]
    inputs = [
        [f.name, assumption_text(getattr(a, f.name)), NOTES[f.name]] for f in fields(a)
    ]
    inputs += [[name, value, "Fixed setting."] for name, value in result.fixed]
    return [
        Section("Read this first", (NOT_OWNER, STATE_COST, SOURCE_NOTE)),
        Section("Setup", (setup, UNITS)),
        Section(
            "Methods",
            (),
            (
                [
                    "method",
                    "avoided",
                    "avoided 95% interval",
                    "avoided per dollar",
                    "treated bridges",
                    "poor share year 10",
                    "poor share mean",
                ],
                rows,
            ),
        ),
        Section("Solver", solver_lines, (["item", "value"], facts)),
        Section("Assumptions", (), (["name", "value", "note"], inputs)),
        Section("Files", (CALIBRATION, "plan.csv lists the MILP plan.")),
        Section("Notice", (NOTICE, DISCLAIMER)),
    ]


def md_text(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>|&~])", r"\\\1", text.replace("\n", " "))


def analysis_md(result: AnalysisResult) -> str:
    out = ["# bridgeplan analysis", ""]
    for s in sections(result):
        out += [f"## {s.title}", ""]
        for line in s.lines:
            out += [md_text(line), ""]
        if s.table:
            head, body = s.table
            out.append("| " + " | ".join(md_text(h) for h in head) + " |")
            out.append("|" + "---|" * len(head))
            for row in body:
                out.append("| " + " | ".join(md_text(c) for c in row) + " |")
            out.append("")
    return "\n".join(out)


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def analysis_html(result: AnalysisResult) -> str:
    out = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>bridgeplan analysis</title>",
        "</head>",
        "<body>",
        "<h1>bridgeplan analysis</h1>",
    ]
    for s in sections(result):
        out.append(f"<h2>{esc(s.title)}</h2>")
        out += [f"<p>{esc(line)}</p>" for line in s.lines]
        if s.table:
            head, body = s.table
            out.append("<table>")
            out.append("<tr>" + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>")
            for row in body:
                out.append(
                    "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>"
                )
            out.append("</table>")
    out += ["</body>", "</html>", ""]
    return "\n".join(out)


def readme_text() -> str:
    return "\n".join(
        ["bridgeplan plan output", "", SOURCE_NOTE, "", NOTICE, "", DISCLAIMER, ""]
    )


def check_target(path: Path, folder: Path) -> None:
    where = f"{shown(path.name)} in {shown(folder)}"
    if path.is_symlink():
        raise OutputError(f"{where} is a symbolic link. Choose another --out.")
    if path.exists() and not path.is_file():
        raise OutputError(f"{where} is not a regular file. Choose another --out.")
    if path.resolve().parent != folder.resolve():
        raise OutputError(f"{where} is outside the output folder.")


def check_folder(out: Path) -> None:
    """Refuse a bad folder or a bad target before any work is done."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise OutputError(f"{shown(out)} is not a normal folder. Choose another --out.")
    for name in (*FILE_NAMES, README_NAME):
        check_target(out / name, out)


def write_analysis(out: Path, result: AnalysisResult) -> None:
    """Write the five files into out. README.txt is kept if it exists."""
    check_folder(out)
    files = {
        "metrics.csv": metrics_csv(result),
        "plan.csv": plan_csv(result),
        "analysis.md": analysis_md(result),
        "analysis.html": analysis_html(result),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8", newline="")
    readme = out / README_NAME
    if not readme.exists():
        readme.write_text(readme_text(), encoding="utf-8", newline="")
