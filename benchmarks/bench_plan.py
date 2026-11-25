"""Plan benchmark: size ladder and baselines on hash samples of bridges.

Without --raw it uses the examples/ panel, a 0.25 percent hash sample, and
runs only the samples that fit inside it (0.1 percent and 0.25 percent).
Larger samples need the zips from `bridgeplan fetch`.
"""

import argparse
import importlib.metadata
import math
import os
import platform
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from bridgeplan import (
    baselines,
    cli,
    columnar,
    fetch,
    measured,
    panel,
    plan_inputs,
    plan_run,
)
from bridgeplan.assumptions import Assumptions, load_assumptions
from bridgeplan.ladder import solve_ladder
from bridgeplan.markov import DEFAULT_EM, FIXED_500, EmControl
from bridgeplan.metrics_plan import MethodPlan, compare_plans
from bridgeplan.options import PLAN_YEARS, Options, Plan, need_plan_fields
from bridgeplan.plan import SolveSettings
from bridgeplan.plan_inputs import UnitCosts
from bridgeplan.risk import ActionEffects
from bridgeplan.safe_text import shown
from bridgeplan.types import NARROW, BridgeKey, BridgeTable, CohortModel, Counts, Panel

EXAMPLES_RATE = measured.EXAMPLES_SAMPLE
SAMPLE_PERCENT = (0.1, 1.0, 5.0)
LEVELS = (0.5, 1.0, 2.0)
OWNER_BRIDGES = 200
OWNER_LEVEL = 0.5
SMALL_RUN = 5000
REPEATS = 3
MAX_REPEATS = 25
QUICK_PERCENT = 0.02
QUICK_LIMIT = 3.0
CHECK_TOL = 1e-9
BASELINES = ("worst_first", "worst_first_menu", "greedy_ratio")


@dataclass(frozen=True)
class Method:
    name: str
    seconds: float
    objective: float
    share: float
    poor_year10: float


@dataclass(frozen=True)
class Run:
    label: str
    bridges: int
    level: float
    yearly_budget: float
    largest_cost: float
    options_before: int
    options_after: int
    build_seconds: float
    lp_seconds: float
    lp_bound: float
    fractional: int
    status: str
    milp_seconds: float
    gap: float
    step: str
    heuristic: bool
    dual_bound: float
    tolerance: float
    poor_do_nothing: float
    methods: tuple[Method, ...]

    def method(self, name: str) -> Method:
        return next(m for m in self.methods if m.name == name)


@dataclass(frozen=True)
class Case:
    """A fitted sample: the models and the plan portfolio."""

    model: CohortModel
    effects: ActionEffects
    table: BridgeTable
    keys: tuple[BridgeKey, ...]
    start_year: int
    bridges_in_file: int
    fit_seconds: float


def positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text[:40]!r}") from None
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"must be above 0 and finite: {text[:40]!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench_plan", description=__doc__)
    parser.add_argument("--raw", help="folder with the NBI zips, for the full samples")
    parser.add_argument("--examples", default="examples")
    parser.add_argument("--samples", nargs="+", type=positive, metavar="PERCENT")
    parser.add_argument("--ten-percent", action="store_true", help="add the 10% sample")
    parser.add_argument("--levels", nargs="+", type=positive, default=LEVELS)
    parser.add_argument("--time-limit", type=positive, help="seconds per MILP")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--no-owner", action="store_true")
    parser.add_argument("--quick", action="store_true", help="tiny run for CI")
    return parser


def percents(args: argparse.Namespace) -> list[float]:
    if args.quick:
        return [QUICK_PERCENT]
    out = list(args.samples or SAMPLE_PERCENT)
    if args.ten_percent:
        out.append(10.0)
    return out


def check_args(args: argparse.Namespace) -> str | None:
    if not 1 <= args.repeats <= MAX_REPEATS:
        return f"--repeats must be from 1 to {MAX_REPEATS}"
    chosen = percents(args)
    if any(p > 100 for p in chosen):
        return "--samples must be at most 100 (percent of bridges)"
    if len(set(chosen)) < len(chosen):
        return "--samples has a value twice"
    return None


def versions() -> list[str]:
    ver = importlib.metadata.version
    return [
        f"machine: {platform.platform()}, {platform.machine()}, {os.cpu_count()} cores",
        f"python {platform.python_version()}, numpy {ver('numpy')},"
        f" highspy {ver('highspy')}",
    ]


def restrict(data: Panel, rate: float) -> Panel:
    """Bridges of the panel inside a smaller hash sample."""
    if rate >= data.sample:
        return data
    names = [(k.state, k.structure) for k in data.keys]
    inside = np.array([panel.in_sample(s, t, rate) for s, t in names], dtype=bool)
    rows = inside[data.bridge]
    used = np.flatnonzero(inside)
    new_id = np.zeros(len(names), dtype=np.int64)
    new_id[used] = np.arange(len(used))
    columns = {k: getattr(data, k)[rows] for k in NARROW}
    columns["bridge"] = new_id[data.bridge[rows]].astype(NARROW["bridge"])
    return panel.from_columns(
        [names[i] for i in used.tolist()], columns, Counts({}), rate, None
    )


def sample_panel(
    percent: float, zips: dict[int, Path] | None, examples: Path
) -> Panel | None:
    rate = percent / 100
    if zips is not None:
        return columnar.build_panel(zips, rate)
    if rate > EXAMPLES_RATE:
        return None
    return restrict(measured.read_examples(examples), rate)


def prepare(data: Panel, a: Assumptions, control: EmControl) -> Case:
    start = perf_counter()
    start_year = int(data.file_year.max()) + 1
    table, keys = plan_run.portfolio(data, start_year)
    model, effects = plan_run.fit_models(data, a, control)
    return Case(
        model, effects, table, keys, start_year, data.n_bridges, perf_counter() - start
    )


def owner_case(case: Case, count: int = OWNER_BRIDGES) -> Case:
    """The count bridges with the smallest key hash."""
    hashes = [panel.key_hash(k.state, k.structure) for k in case.keys]
    order = sorted(range(len(hashes)), key=hashes.__getitem__)
    keep = np.sort(np.array(order[:count], dtype=np.int64))
    keys = tuple(case.keys[i] for i in keep.tolist())
    return replace(case, table=plan_run.take(case.table, keep), keys=keys)


def timed(make: Callable[[], Plan]) -> tuple[Plan, float]:
    start = perf_counter()
    plan = make()
    return plan, perf_counter() - start


def one_run(
    case: Case, label: str, level: float, a: Assumptions, costs: UnitCosts
) -> Run:
    table = case.table
    area = need_plan_fields(table)[0]
    start = perf_counter()
    full, menu = plan_run.make_menu(
        case.model, table, case.effects, costs, a, case.start_year
    )
    build = perf_counter() - start
    money = plan_run.yearly_money(table, costs, level)
    rating = baselines.likely_rating(case.model, table, case.start_year, PLAN_YEARS)
    settings = SolveSettings.from_assumptions(a)
    milp = solve_ladder(menu, money, settings, len(full))
    steps: list[tuple[str, Options, Callable[[], Plan]]] = [
        ("worst_first", full, lambda: baselines.worst_first(full, money, rating, area)),
        (
            "worst_first_menu",
            menu,
            lambda: baselines.worst_first_menu(menu, money, rating, area),
        ),
        ("greedy_ratio", menu, lambda: baselines.greedy_ratio(menu, money)),
    ]
    items: list[MethodPlan] = []
    seconds: dict[str, float] = {}
    for name, options, make in steps:
        plan, seconds[name] = timed(make)
        items.append(MethodPlan(name, options, plan))
    items.append(MethodPlan("milp", menu, milp.plan))
    seconds["milp"] = milp.seconds
    found = {
        m.method: m
        for m in compare_plans(
            case.model, table, case.effects, case.start_year, a.tail_years, items
        )
    }
    best = milp.objective
    methods = tuple(
        Method(
            i.name,
            seconds[i.name],
            i.plan.objective,
            i.plan.objective / best if best > 0 else math.nan,
            found[i.name].share_year10,
        )
        for i in items
    )
    return Run(
        label=label,
        bridges=len(table),
        level=level,
        yearly_budget=money[0],
        largest_cost=float(menu.cost.max(initial=0.0)),
        options_before=milp.options_before,
        options_after=milp.options_after_prune,
        build_seconds=build,
        lp_seconds=milp.lp_seconds,
        lp_bound=milp.lp_bound,
        fractional=milp.fractional,
        status=milp.status,
        milp_seconds=milp.seconds,
        gap=milp.gap,
        step=milp.step,
        heuristic=milp.heuristic,
        dual_bound=milp.dual_bound,
        tolerance=a.gap,
        poor_do_nothing=found["do_nothing"].share_year10,
        methods=methods,
    )


def repeats_for(bridges: int, repeats: int = REPEATS) -> int:
    return repeats if bridges < SMALL_RUN else 1


def median_run(runs: Sequence[Run]) -> Run:
    """The first run with every time replaced by its median."""
    first = runs[0]

    def mid(get: Callable[[Run], float]) -> float:
        return statistics.median(get(r) for r in runs)

    methods = tuple(
        replace(m, seconds=statistics.median(r.method(m.name).seconds for r in runs))
        for m in first.methods
    )
    return replace(
        first,
        build_seconds=mid(lambda r: r.build_seconds),
        lp_seconds=mid(lambda r: r.lp_seconds),
        milp_seconds=mid(lambda r: r.milp_seconds),
        methods=methods,
    )


def check_run(run: Run) -> list[str]:
    """Problems found."""
    problems = []
    top = run.method("milp").objective
    for name in BASELINES:
        value = run.method(name).objective
        if run.dual_bound < value - CHECK_TOL * (1 + abs(value)):
            problems.append(f"{run.label} level {run.level:g}: bound below {name}")
        finished = run.status == "optimal"
        if finished and top * (1 + run.tolerance) < value - CHECK_TOL * (1 + value):
            problems.append(f"{run.label} level {run.level:g}: MILP below {name}")
    return problems


def number(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return "open" if math.isinf(value) else f"{value:.4g}"


def format_run(run: Run) -> list[str]:
    share = run.largest_cost / run.yearly_budget if run.yearly_budget > 0 else math.nan
    no_lp = math.isnan(run.lp_bound)
    lp_bound = "n/a" if no_lp else format(run.lp_bound, ".6g")
    fractional = "n/a" if no_lp else str(run.fractional)
    lines = [
        f"{run.label}, level {run.level:g}: {run.bridges} bridges,"
        f" yearly budget {run.yearly_budget:.6g},"
        f" largest option {run.largest_cost:.6g} ({number(share)} of a year)",
        f"  options {run.options_before} before pruning, {run.options_after} after;"
        f" build {run.build_seconds:.3f} s",
        f"  LP {run.lp_seconds:.3f} s, bound {lp_bound},"
        f" fractional bridges F {fractional}",
        f"  MILP status {run.status}, {run.milp_seconds:.3f} s (includes the LP),"
        f" gap {number(run.gap)}, step {run.step},"
        f" heuristic {'yes' if run.heuristic else 'no'}",
        f"  poor deck area share in year 10 without work: {run.poor_do_nothing:.4f}",
        "  method            seconds    objective   share of MILP   poor share y10",
    ]
    for m in run.methods:
        lines.append(
            f"  {m.name:<16} {m.seconds:>8.3f} {m.objective:>12.6g}"
            f" {number(m.share) if math.isnan(m.share) else format(m.share, '.4f'):>14}"
            f" {m.poor_year10:>16.4f}"
        )
    return lines


def run_level(
    case: Case,
    label: str,
    level: float,
    a: Assumptions,
    costs: UnitCosts,
    repeats: int,
) -> Run:
    count = repeats_for(len(case.table), repeats)
    runs = [one_run(case, label, level, a, costs) for _ in range(count)]
    return median_run(runs)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    problem = check_args(args)
    if problem:
        print(f"bench_plan: {problem}", file=sys.stderr)
        return 2
    try:
        a = replace(load_assumptions(), time_limit=args.time_limit or 300.0, gap=1e-4)
        if args.quick:
            a = replace(a, time_limit=QUICK_LIMIT)
        control = FIXED_500 if args.quick else DEFAULT_EM
        levels = (1.0,) if args.quick else tuple(args.levels)
        zips = None
        if args.raw:
            zips, _ = cli.gated_zips(cli.find_zips(Path(args.raw)))
        costs = plan_inputs.load_unit_costs()
        for line in versions():
            print(line)
        print(f"settings: time limit {a.time_limit:g} s, gap {a.gap:g}, seed {a.seed}")
        last: Case | None = None
        last_percent = 0.0
        problems: list[str] = []
        for percent in percents(args):
            data = sample_panel(percent, zips, Path(args.examples))
            label = f"{percent:g} percent"
            if data is None:
                print(f"{label}: skipped, it needs --raw (examples hold 0.25 percent)")
                continue
            if data.n_bridges == 0:
                print(
                    f"bench_plan: the {label} sample holds no bridges", file=sys.stderr
                )
                return 2
            case = prepare(data, a, control)
            print(
                f"{label}: {case.bridges_in_file} bridges in the sample,"
                f" {len(case.table)} in the plan, fit {case.fit_seconds:.1f} s"
            )
            for level in levels:
                run = run_level(case, label, level, a, costs, args.repeats)
                problems += check_run(run)
                print("\n".join(format_run(run)))
            if percent >= last_percent:
                last, last_percent = case, percent
        if last is None:
            print("bench_plan: no sample could run", file=sys.stderr)
            return 1
        if not args.no_owner:
            owner = owner_case(last)
            run = run_level(owner, "owner case", OWNER_LEVEL, a, costs, args.repeats)
            problems += check_run(run)
            print("\n".join(format_run(run)))
    except (fetch.FetchError, measured.MeasuredError, ValueError) as e:
        print(f"bench_plan: {shown(e, 400)}", file=sys.stderr)
        return 1
    for p in problems:
        print(f"bench_plan: check failed: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
