"""The full run behind `bridgeplan reproduce`: scores and plans from the NBI zips.

It builds the "full" block of measured.json: the evaluation at FULL_SAMPLE, the
plans at PLAN_SAMPLE for PLAN_LEVELS, the inputs (years, sha256, zip bytes) and
a run record (seconds per stage, peak memory, versions). The run record is a
record of one run and is never compared.
"""

import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from bridgeplan import (
    cache,
    columnar,
    evaluate,
    ladder,
    measured,
    options,
    plan_inputs,
    plan_run,
)
from bridgeplan.assumptions import Assumptions, load_assumptions
from bridgeplan.bootstrap import Interval
from bridgeplan.markov import DEFAULT_EM, EmControl
from bridgeplan.outputs import AnalysisResult
from bridgeplan.safe_text import shown
from bridgeplan.types import Panel

FULL_SAMPLE = 0.10
PLAN_SAMPLE = 0.05
PLAN_LEVELS = (0.5, 1.0, 2.0)
PLAN_TOL = 1e-6
BLOCK = "full"
STEPS = {
    "optimal": ("milp_optimal", "empty"),
    "time_limit": ("incumbent", "fix_and_solve"),
}

Build = Callable[[Mapping[int, Path], float, int | None], Panel]


def to_bytes(peak: int, system: str) -> int:
    """Linux reports kilobytes, macOS bytes."""
    return peak if system == "darwin" else peak * 1024


def peak_rss_bytes() -> int:
    """Peak memory of this process."""
    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return to_bytes(peak, sys.platform)


def interval(box: Interval) -> dict[str, float]:
    return {"estimate": box.estimate, "lower": box.lower, "upper": box.upper}


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def level_block(result: AnalysisResult) -> dict[str, Any]:
    methods = {}
    for row in result.rows:
        m, i = row.metrics, row.intervals
        methods[m.method] = {
            "avoided": interval(i.avoided),
            "per_dollar": interval(i.per_dollar),
            "treated": m.treated,
            "spend": float(m.spend.sum()),
            "share_year10": m.share_year10,
            "share_mean": m.share_mean,
        }
    s = result.milp
    return {
        "yearly_budget": result.yearly_budget,
        "methods": methods,
        "solver": {
            "status": s.status,
            "step": s.step,
            "heuristic": s.heuristic,
            "objective": s.objective,
            "nodes": s.nodes,
            "seconds": round(s.seconds, 1),
            "dual_bound": finite(s.dual_bound),
            "gap": finite(s.gap),
            "lp_bound": finite(s.lp_bound),
            "fractional": s.fractional,
            "options_before": s.options_before,
            "options_after_prune": s.options_after_prune,
            "options_after_fixing": s.options_after_fixing,
        },
    }


def plan_block(
    data: Panel,
    a: Assumptions,
    levels: Sequence[float],
    costs: plan_inputs.UnitCosts,
    control: EmControl = DEFAULT_EM,
) -> dict[str, Any]:
    if len(data) == 0:
        raise measured.MeasuredError("the plan panel has no inspections")
    start = int(data.file_year.max()) + 1
    table, keys = plan_run.portfolio(data, start, costs)
    model, effects = plan_run.fit_models(data, a, control)
    fixed = plan_run.fixed_settings(control)
    by_level = {}
    for level in levels:
        result = plan_run.analyse(
            model, table, keys, effects, costs, a, level, start, fixed
        )
        by_level[f"{level:g}"] = level_block(result)
    return {
        "start_year": start,
        "bridges": len(keys),
        "time_limit": a.time_limit,
        "gap": a.gap,
        "seed": a.seed,
        "tail_years": a.tail_years,
        "levels": by_level,
    }


def run_record(seconds: Mapping[str, float]) -> dict[str, Any]:
    return {
        "seconds": {k: round(float(v), 1) for k, v in seconds.items()},
        "peak_rss_bytes": peak_rss_bytes(),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "highspy": importlib.metadata.version("highspy"),
    }


def quiet(text: str) -> None:
    pass


@dataclass(frozen=True)
class FullSettings:
    sample: float = FULL_SAMPLE
    plan_sample: float = PLAN_SAMPLE
    levels: tuple[float, ...] = PLAN_LEVELS
    evaluation: measured.Settings = measured.FULL_SETTINGS
    assumed: Assumptions | None = None


def compute(
    zips: Mapping[int, Path],
    hashes: Mapping[int, str],
    settings: FullSettings | None = None,
    build: Build = columnar.build_panel,
    clock: Callable[[], float] = time.perf_counter,
    started: float | None = None,
    note: Callable[[str], None] = quiet,
) -> dict[str, Any]:
    """The full block. zips must already be verified and gated."""
    s = settings or FullSettings()
    a = replace(s.assumed or load_assumptions(), plan_sample=s.plan_sample)
    for level in s.levels:
        plan_run.check_inputs(a, level)
    ev = s.evaluation
    t0 = clock()
    first = t0 if started is None else started
    note("building the panels")
    data = build(zips, s.sample, None)
    need = max(ev.origins) + evaluate.HORIZON
    if len(data) == 0 or int(data.year.max()) < need:
        raise measured.MeasuredError(
            f"the panel has no inspections in {need}."
            " Run bridgeplan fetch for 2000 to 2025 first."
        )
    origins = sorted(set(ev.origins) | set(ev.multi_origins))
    early = {o: build(zips, s.sample, o) for o in origins}
    small = build(zips, s.plan_sample, None)
    t1 = clock()
    note(f"panels done in {t1 - t0:.0f} s, scoring the forecasts")
    block = measured.compute(data, ev, early)
    t2 = clock()
    note(f"scores done in {t2 - t1:.0f} s, planning")
    costs = plan_inputs.load_unit_costs()
    plan = plan_block(small, a, s.levels, costs, ev.control)
    t3 = clock()
    block["inputs"] = {
        "sample": s.sample,
        "plan_sample": s.plan_sample,
        "years": sorted(zips),
        "sha256": {str(y): hashes[y] for y in sorted(zips)},
        "zip_bytes": sum(zips[y].stat().st_size for y in zips),
    }
    block["plan"] = plan
    block["run"] = run_record(
        {
            "checks": t0 - first,
            "panels": t1 - t0,
            "evaluate": t2 - t1,
            "plan": t3 - t2,
            "total": t3 - first,
        }
    )
    return cast(dict[str, Any], json.loads(json.dumps(block, allow_nan=False)))


def summary_lines(block: dict[str, Any]) -> list[str]:
    plan, run = block["plan"], block["run"]
    lines = [f"plan: {plan['bridges']} bridges from {plan['start_year']}"]
    for name, level in plan["levels"].items():
        solver, methods = level["solver"], level["methods"]
        best = methods["milp"]["avoided"]["estimate"]
        shares = ", ".join(
            f"{m} {methods[m]['avoided']['estimate'] / best:.4f}"
            for m in ("worst_first", "worst_first_menu", "greedy_ratio")
            if best > 0
        )
        gap = "open" if solver["gap"] is None else format(solver["gap"], ".3g")
        lines.append(
            f"level {name}: solver {solver['status']}, gap {gap},"
            f" step {solver['step']}; share of the MILP value: {shares or 'n/a'}"
        )
    lines.append(
        f"run: {run['seconds']['total']:.0f} s,"
        f" peak memory {run['peak_rss_bytes'] / 1e9:.2f} GB,"
        f" zips {block['inputs']['zip_bytes'] / 1e9:.2f} GB"
    )
    return lines


def close(expected: Any, actual: Any, path: str) -> list[str]:
    """Like measured.compare, with a relative tolerance above 1."""
    both = all(
        isinstance(v, int | float) and not isinstance(v, bool)
        for v in (expected, actual)
    )
    if both and (isinstance(expected, float) or isinstance(actual, float)):
        if abs(expected - actual) <= PLAN_TOL * max(1.0, abs(expected)):
            return []
        got, want = shown(repr(actual)), shown(repr(expected))
        return [f"{shown(path)} is {got}, expected {want}"]
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            where = f"{path}/{key}"
            if key not in expected or key not in actual:
                word = "new" if key not in expected else "missing"
                out.append(f"{shown(where)} is {word}")
            else:
                out += close(expected[key], actual[key], where)
        return out
    return measured.compare(expected, actual, 0.0, path)


def under(objective: Any, bound: Any) -> bool:
    """A plan value can never be above a valid bound. An open bound passes."""
    if bound is None:
        return True
    return bool(objective <= bound + PLAN_TOL * max(1.0, abs(bound)))


def compare_solver(old: dict[str, Any], new: dict[str, Any], path: str) -> list[str]:
    """Plans can differ at a time limit, but each must respect the other's bound."""
    problems = []
    for key in ("options_before", "options_after_prune"):
        problems += close(old[key], new[key], f"{path}/solver/{key}")
    if not under(new["objective"], old["dual_bound"]):
        problems.append(f"{path}/solver/objective is above the recorded bound")
    if not under(old["objective"], new["dual_bound"]):
        problems.append(f"{path}/solver/dual_bound is below the recorded objective")
    if new["dual_bound"] is None and old["dual_bound"] is not None:
        problems.append(f"{path}/solver/dual_bound is open, the recorded one is not")
    return problems


def check_milp(level: dict[str, Any], path: str) -> list[str]:
    """Checks on one new MILP result that hold on any machine."""
    s, methods = level["solver"], level["methods"]
    milp, greedy = methods["milp"], methods["greedy_ratio"]
    value, bound = s["objective"], s["dual_bound"]
    problems = []
    if s["step"] not in STEPS.get(s["status"], ()):
        status, step = shown(repr(s["status"])), shown(repr(s["step"]))
        problems.append(f"{path}/solver has status {status} with step {step}")
    estimate = milp["avoided"]["estimate"]
    problems += close(value, estimate, f"{path}/methods/milp/avoided/estimate")
    if not under(greedy["avoided"]["estimate"], value):
        problems.append(f"{path}/solver/objective is below the greedy ratio value")
    if not under(milp["spend"], options.PLAN_YEARS * level["yearly_budget"]):
        problems.append(f"{path}/methods/milp/spend is above the budget")
    if not under(value, bound):
        problems.append(f"{path}/solver/objective is above its own bound")
    top = math.inf if bound is None else bound
    want = finite(ladder.relative_gap(value, top))
    problems += close(want, s["gap"], f"{path}/solver/gap")
    return problems


def compare_milp(old: dict[str, Any], new: dict[str, Any], path: str) -> list[str]:
    """The MILP row is compared only when both runs found the same value."""
    if close(old["solver"]["objective"], new["solver"]["objective"], path):
        return []
    where = f"{path}/methods/milp"
    return close(old["methods"]["milp"], new["methods"]["milp"], where)


def compare_plan(expected: Any, actual: Any) -> list[str]:
    try:
        old, new = dict(expected), dict(actual)
        old_levels, new_levels = dict(old.pop("levels")), dict(new.pop("levels"))
        problems = close(old, new, "/plan")
        if sorted(old_levels) != sorted(new_levels):
            return [*problems, "/plan/levels has other budget levels"]
        for name in sorted(old_levels):
            a, b = dict(old_levels[name]), dict(new_levels[name])
            where = f"/plan/levels/{name}"
            problems += check_milp(b, where)
            problems += compare_milp(a, b, where)
            problems += compare_solver(a.pop("solver"), b.pop("solver"), where)
            a["methods"], b["methods"] = dict(a["methods"]), dict(b["methods"])
            a["methods"].pop("milp"), b["methods"].pop("milp")
            problems += close(a, b, where)
    except (KeyError, TypeError, ValueError) as e:
        return [f"/plan has another layout: {shown(repr(e))}"]
    return problems


def compare_full(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Differences between two full blocks. The run record is not compared."""
    problems = measured.compare_blocks(expected, actual)
    problems += measured.compare(
        expected.get("inputs"), actual.get("inputs"), 0.0, "/inputs"
    )
    return problems + compare_plan(expected.get("plan"), actual.get("plan"))


def load_file(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as e:
        raise measured.MeasuredError(
            f"{shown(path)} is not readable: {shown(repr(e))}"
        ) from e
    if not isinstance(data, dict):
        raise measured.MeasuredError(f"{shown(path)} is not a measured.json file")
    return data


def load_full(path: Path) -> dict[str, Any]:
    block = load_file(path).get(BLOCK)
    if not isinstance(block, dict):
        raise measured.MeasuredError(
            f"{shown(path)} has no full block. Run bridgeplan reproduce --write."
        )
    return block


def write_full(path: Path, block: dict[str, Any]) -> None:
    """Put the full block into measured.json and keep the rest of the file."""
    try:
        cache.check_target(path)
    except cache.CacheError as e:
        raise measured.MeasuredError(str(e)) from e
    data = load_file(path)
    data[BLOCK] = block
    part = path.with_name(path.name + ".part")
    if part.is_symlink():
        raise measured.MeasuredError(f"{shown(part)} is a symbolic link. Remove it.")
    part.write_text(measured.dump(data), encoding="ascii")
    os.replace(part, path)
