"""Make or check site/data.json, the numbers behind the static demo.

Usage:
  python scripts/make_site_data.py build [--examples examples] [--out PATH]
  python scripts/make_site_data.py --check [--examples examples] [--out PATH]

Inputs are committed files only: src/bridgeplan/measured.json for the forecast
scores, and a run of the package on examples/ (a 0.25 percent hash sample)
for the reliability bins, the pooled matrix and the plans. The plan step uses
fixed EM steps and a solver gap of 2 percent. Every budget level finished
with status optimal inside the gap on the machine that made the file. The file
holds aggregates only: no bridge ids or names. The numbers are regression
values for that sample, not results for the whole country.
"""

import argparse
import importlib.metadata
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import make_examples

from bridgeplan import (
    evaluate,
    measured,
    metrics,
    multistep,
    outputs,
    panel,
    plan_inputs,
    plan_run,
)
from bridgeplan.assumptions import NOTES, load_assumptions
from bridgeplan.markov import FIXED_500
from bridgeplan.metrics_plan import DO_NOTHING
from bridgeplan.options import PLAN_YEARS
from bridgeplan.safe_text import shown
from bridgeplan.types import CohortModel, Panel

SCHEMA = 1
TOL = 1e-6
MAX_LINES = 25
DEMO_GAP = 0.02
DEMO_LIMIT = 120.0
BINS = 10
ORIGINS = (2016, 2019)
JSON_NAME = "data.json"
METRICS = ("accuracy", "within_one", "mae", "brier", "log_loss", "rps")
MODELS = ("persistence", "empirical", "pooled", "cohort")
METHODS = (DO_NOTHING, "worst_first", "worst_first_menu", "greedy_ratio", "milp")
RELAXED = ("status", "gap", "step", "heuristic", "objective", "dual_bound")
LIMIT_NOTE = (
    f"the {DEMO_LIMIT:g} s solver limit depends on machine speed, so only the "
    "objective and the bound are compared and the MILP row is not compared"
)
SOURCE = (
    "Numbers come from the examples/ sample, a 0.25 percent hash sample of "
    "National Bridge Inventory records. They are regression values for that "
    "sample, not results for the whole country."
)


def default_path() -> Path:
    return Path(__file__).resolve().parent.parent / "site" / JSON_NAME


def interval(box: Any) -> dict[str, float]:
    return {"estimate": box.estimate, "lower": box.lower, "upper": box.upper}


def forecast_windows(block: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for origin in ORIGINS + (2022,):
        key = str(origin)
        counts = block["baselines"]["windows"][key]["counts"]
        tables: dict[str, Any] = {}
        for part in ("baselines", "chain"):
            tables.update(block[part]["windows"][key]["bootstrap"]["metrics"])
        out.append(
            {
                "origin": origin,
                "n_test": counts["n_test"],
                "n_work": counts["n_work"],
                "work_share": counts["work_share"],
                "kappa": block["chain"]["windows"][key]["kappa"],
                "models": {m: {k: tables[m][k] for k in METRICS} for m in MODELS},
            }
        )
    return out


def reliability(data: Panel, origin: int) -> dict[str, Any]:
    view = panel.start_view(data, panel.restrict_dates(data, origin), origin)
    tr = panel.transitions(data, "main", view)
    split = evaluate.split_origin(tr, origin)
    fitted = evaluate.fit_models(split, measured.CI_KAPPAS, FIXED_500)[1]
    cohort = cast(CohortModel, fitted["cohort"])
    found = multistep.scored(data, cohort, origin, view)
    bins = metrics.reliability_table(found.p, found.poor, BINS)
    return {
        "origin": origin,
        "n": len(found.p),
        "n_poor": int(found.poor.sum()),
        "bins": [
            {"n": b.n, "mean_pred": b.mean_pred, "mean_obs": b.mean_obs} for b in bins
        ],
    }


def solver_block(result: outputs.AnalysisResult) -> dict[str, Any]:
    m = result.milp
    return {
        "status": m.status,
        "gap": m.gap,
        "step": m.step,
        "heuristic": m.heuristic,
        "objective": m.objective,
        "dual_bound": m.dual_bound,
        "options_before": m.options_before,
        "options_after_prune": m.options_after_prune,
    }


def level_block(result: outputs.AnalysisResult) -> dict[str, Any]:
    methods = {}
    for row in result.rows:
        m, i = row.metrics, row.intervals
        methods[m.method] = {
            "spend": [float(v) for v in m.spend],
            "share": [float(v) for v in m.share],
            "avoided": interval(i.avoided),
            "per_dollar": interval(i.per_dollar),
            "treated": m.treated,
        }
    return {
        "yearly_budget": result.yearly_budget,
        "methods": methods,
        "solver": solver_block(result),
    }


def plans(data: Panel) -> dict[str, Any]:
    a = replace(load_assumptions(), gap=DEMO_GAP, time_limit=DEMO_LIMIT)
    costs = plan_inputs.load_unit_costs()
    start = int(data.file_year.max()) + 1
    table, keys = plan_run.portfolio(data, start)
    model, effects = plan_run.fit_models(data, a, FIXED_500)
    fixed = plan_run.fixed_settings(FIXED_500)
    levels = {}
    for level in a.budget_levels:
        result = plan_run.analyse(
            model, table, keys, effects, costs, a, level, start, fixed
        )
        levels[f"{level:g}"] = level_block(result)
    rows = [
        {
            "name": f.name,
            "value": outputs.assumption_text(getattr(a, f.name)),
            "note": NOTES[f.name],
        }
        for f in fields(a)
    ]
    rows += [{"name": k, "value": v, "note": "Fixed setting."} for k, v in fixed]
    pooled = model.pooled.matrix
    return {
        "start_year": start,
        "years": list(range(start, start + PLAN_YEARS)),
        "bridges": len(keys),
        "levels": [f"{v:g}" for v in a.budget_levels],
        "by_level": levels,
        "assumptions": rows,
        "matrix": [[float(v) for v in row] for row in pooled],
    }


def build_data(folder: Path) -> dict[str, Any]:
    block = measured.load_packaged()
    data = measured.read_examples(folder)
    plan = plans(data)
    out = {
        "schema": SCHEMA,
        "source": SOURCE,
        "highspy": importlib.metadata.version("highspy"),
        "sample": measured.EXAMPLES_SAMPLE,
        "panel": {k: block["panel"][k] for k in ("rows", "bridges")},
        "forecasts": {
            "metrics": list(METRICS),
            "models": list(MODELS),
            "windows": forecast_windows(block),
            "reliability": [reliability(data, o) for o in ORIGINS],
        },
        "plans": plan,
    }
    return cast(dict[str, Any], json.loads(json.dumps(out, allow_nan=False)))


def dump(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n"


def compare(expected: Any, actual: Any, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            where = f"{shown(path)}/{key}"
            if key not in expected:
                out.append(f"{where} is new")
            elif key not in actual:
                out.append(f"{where} is missing")
            else:
                out += compare(expected[key], actual[key], where)
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{shown(path)} has {len(actual)} items, expected {len(expected)}"]
        return [
            p
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            for p in compare(e, a, f"{shown(path)}[{i}]")
        ]
    floats = isinstance(expected, float) or isinstance(actual, float)
    numbers = all(
        isinstance(v, int | float) and not isinstance(v, bool)
        for v in (expected, actual)
    )
    if floats and numbers:
        if abs(expected - actual) <= TOL * max(1.0, abs(expected)):
            return []
    elif expected == actual and type(expected) is type(actual):
        return []
    return [f"{shown(path)} is {shown(repr(actual))}, expected {shown(repr(expected))}"]


def inside(a: dict[str, Any], b: dict[str, Any]) -> bool:
    near = abs(a["objective"] - b["objective"]) <= DEMO_GAP * abs(a["objective"])
    low = b["dual_bound"] >= a["objective"] * (1 - TOL)
    high = b["objective"] <= a["dual_bound"] * (1 + TOL)
    return bool(near and low and high and math.isfinite(b["dual_bound"]))


def relax_solver(expected: Any, actual: Any) -> tuple[list[str], list[str]]:
    """Accept time_limit for a recorded optimal when the run stays inside the gap."""
    bad: list[str] = []
    swaps: list[str] = []
    try:
        old, new = expected["plans"]["by_level"], actual["plans"]["by_level"]
        for level in sorted(set(old) & set(new)):
            a, b = old[level]["solver"], new[level]["solver"]
            if (a["status"], b["status"]) != ("optimal", "time_limit"):
                continue
            if not inside(a, b):
                bad.append(f"/plans/by_level/{level}/solver is outside the gap")
                continue
            _ = [a[k] for k in RELAXED]
            _ = old[level]["methods"]["milp"], new[level]["methods"]["milp"]
            swaps.append(level)
    except (KeyError, TypeError):
        return [], []
    if swaps and len(swaps) == len(old):
        return ["every budget level ended at the time limit"], []
    for level in swaps:
        kept = {k: old[level]["solver"][k] for k in RELAXED}
        new[level]["solver"].update(kept)
        new[level]["methods"]["milp"] = old[level]["methods"]["milp"]
    notes = [f"level {v}: status time_limit accepted" for v in swaps]
    return bad, notes


def build(folder: Path, out: Path, make: Callable[[Path], dict[str, Any]]) -> int:
    problems = make_examples.check(folder)
    for p in problems:
        print(f"make_site_data: {shown(p, 400)}", file=sys.stderr)
    if problems:
        return 1
    out.write_text(dump(make(folder)), "ascii")
    print(f"wrote {shown(out)}")
    return 0


def check(folder: Path, path: Path, make: Callable[[Path], dict[str, Any]]) -> int:
    problems = make_examples.check(folder)
    if not problems:
        expected = json.loads(path.read_text(encoding="ascii"))
        made = make(folder)
        bad, notes = relax_solver(expected, made)
        problems = bad + compare(expected, made)
        for n in notes:
            print(f"make_site_data: note, {n} ({LIMIT_NOTE})", file=sys.stderr)
    for p in problems[:MAX_LINES]:
        print(f"make_site_data: {shown(p, 400)}", file=sys.stderr)
    if len(problems) > MAX_LINES:
        print(f"make_site_data: {len(problems) - MAX_LINES} more", file=sys.stderr)
    if problems:
        return 1
    print("site/data.json matches the examples run")
    return 0


def main(
    argv: Sequence[str] | None = None,
    make: Callable[[Path], dict[str, Any]] = build_data,
) -> int:
    parser = argparse.ArgumentParser(prog="make_site_data")
    parser.add_argument("command", nargs="?", choices=["build"])
    parser.add_argument("--examples", default="examples")
    parser.add_argument("--out", default=str(default_path()))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    folder, path = Path(args.examples), Path(args.out)
    try:
        if args.check:
            return check(folder, path, make)
        if args.command != "build":
            parser.error("use build or --check")
        return build(folder, path, make)
    except (measured.MeasuredError, OSError, ValueError, KeyError) as e:
        print(f"make_site_data: {shown(e, 400)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
