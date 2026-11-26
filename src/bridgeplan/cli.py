import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from bridgeplan import (
    cache,
    columnar,
    evaluate,
    fetch,
    full_run,
    measured,
    nbi,
    outputs,
    panel,
    plan_inputs,
    plan_run,
)
from bridgeplan.assumptions import load_assumptions
from bridgeplan.safe_text import shown

USAGE_ERROR = 2
FETCH_ERROR = 1
BUILD_ERROR = 1
EVALUATE_ERROR = 1
PLAN_ERROR = 1
MAX_PROBLEMS = 20
MESSAGE_LIMIT = 400
UNKNOWN_COMMAND = 2
YEAR_DROPPED = 3
REPRODUCE_FAILED = 1
EVALUATE_EPILOG = (
    "exit codes: 0 done, 1 error, 3 the layout gate dropped at least one year. "
    "Writes results.json in --out. Needs the files for 2000 to 2025."
)
REPRODUCE_EPILOG = (
    "--quick recomputes the CI block from the examples folder and compares it with "
    "measured.json (exit 0 same, 1 different or an error). Without --quick the full "
    "run reads the zips for 2000 to 2025 in --raw (default data/raw), recomputes "
    "the full block and compares it with measured.json; --write stores it instead. "
    "--quick with --raw or --write, and --examples without --quick, are usage "
    "errors (exit 2)."
)
PLAN_EPILOG = (
    "exit codes: 0 done, 1 error, 3 the layout gate dropped at least one year. "
    "Writes metrics.csv, plan.csv, analysis.md, analysis.html and README.txt in "
    "--out. A rerun replaces the four files and keeps an existing README.txt. "
    "The files are not written as one step: if a run fails part way, some may "
    "be new and some old, so run plan again. Needs the files for 2000 to 2025 "
    "in --raw."
)
FETCH_EPILOG = (
    "exit codes: 0 all years downloaded and passed the layout gate, "
    "1 fetch error, 3 the layout gate dropped at least one year (listed in the output)"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bridgeplan")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", epilog=FETCH_EPILOG)
    fetch.add_argument(
        "--years",
        default="2000-2025",
        help="years, for example 2000-2025 or 2003,2005",
    )
    fetch.add_argument(
        "--out",
        default="data/raw",
        help="folder inside the current folder for the zips (default data/raw)",
    )

    build = sub.add_parser("build")
    build.add_argument("raw")
    build.add_argument("--sample", type=float, default=0.10)
    build.add_argument("--out", default="data/panel.npz")

    ev = sub.add_parser("evaluate", epilog=EVALUATE_EPILOG)
    ev.add_argument("raw")
    ev.add_argument("--sample", type=float, default=0.10)
    ev.add_argument("--out", default="eval/")

    plan = sub.add_parser("plan", epilog=PLAN_EPILOG)
    plan.add_argument("--raw", default="data/raw")
    plan.add_argument("--sample", type=float, default=0.05)
    plan.add_argument("--seed", type=int, default=1)
    plan.add_argument("--budget-level", type=float, default=1.0)
    plan.add_argument("--out", default="plan/")

    reproduce = sub.add_parser("reproduce", epilog=REPRODUCE_EPILOG)
    reproduce.add_argument("--quick", action="store_true")
    reproduce.add_argument("--examples", help="for --quick (default examples)")
    reproduce.add_argument("--raw", help="folder with the zips (default data/raw)")
    reproduce.add_argument("--write", action="store_true")
    return parser


def run_fetch(years_text: str, out: str) -> int:
    try:
        files = fetch.fetch(fetch.parse_years(years_text), Path(out))
        for f in files:
            print(f"{f.year} {f.sha256} {f.zip_bytes} bytes")
        reports = [fetch.gate_file(f.year, f.path) for f in files]
    except fetch.FetchError as e:
        print(f"bridgeplan fetch: {shown(e, MESSAGE_LIMIT)}", file=sys.stderr)
        return FETCH_ERROR
    result = nbi.apply_gate(reports)
    print(result.summary())
    return YEAR_DROPPED if result.dropped else 0


def find_zips(folder: Path) -> dict[int, Path]:
    if not folder.is_dir():
        raise fetch.FetchError(
            f"folder {shown(folder)} does not exist. Run bridgeplan fetch first."
        )
    found = {}
    for year in range(fetch.FIRST_YEAR, fetch.LAST_YEAR + 1):
        path = folder / f"{year}.zip"
        if path.is_file():
            found[year] = path
    if not found:
        raise fetch.FetchError(
            f"no year zips like 2024.zip in {shown(folder)}."
            " Run bridgeplan fetch first."
        )
    return found


def run_build(
    raw: str,
    sample: float,
    out: str,
    sources: dict[int, fetch.Source] | None = None,
) -> int:
    try:
        panel.check_sample(sample)
        zips = find_zips(Path(raw))
        target = Path(out)
        cache.check_target(target, zips.values())
        hashes = {y: fetch.verify_file(y, p, sources) for y, p in zips.items()}
        result = nbi.apply_gate([fetch.gate_file(y, p) for y, p in zips.items()])
        print(result.summary())
        if not result.kept:
            raise fetch.FetchError(
                "no year passed the layout gate. Run bridgeplan fetch again."
            )
        zips = {y: zips[y] for y in result.kept}
        built = columnar.build_panel(zips, sample)
        cache.save_panel(built, target, {y: hashes[y] for y in zips})
    except (fetch.FetchError, cache.CacheError, ValueError) as e:
        print(f"bridgeplan build: {shown(e, MESSAGE_LIMIT)}", file=sys.stderr)
        return BUILD_ERROR
    except OSError as e:
        print(
            f"bridgeplan build: {shown(e, MESSAGE_LIMIT)}. Run bridgeplan build again.",
            file=sys.stderr,
        )
        return BUILD_ERROR
    print(
        f"sample {sample}, {len(zips)} years, rows {len(built)},"
        f" bridges {built.n_bridges}"
    )
    print(f"wrote {shown(target)}")
    return YEAR_DROPPED if result.dropped else 0


def num(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def summary_lines(block: dict[str, Any]) -> list[str]:
    origin = str(max(block["settings"]["origins"]))
    base = block["baselines"]["windows"][origin]
    chain = block["chain"]["windows"][origin]
    models = {**base["models"], **chain["models"]}
    c = base["counts"]
    first = int(origin) + 1
    lines = [
        f"window {first} to {first + 2}: {c['n_test']} test transitions,"
        f" {c['n_work']} work-flagged ({c['work_share']:.1%}) left out of the main rows"
    ]
    for name in evaluate.MODEL_NAMES:
        m = models[name]["main"]
        lines.append(
            f"{name:<12} n {m['n']} log loss {m['log_loss']:.4f} rps {m['rps']:.5f}"
            f" accuracy {m['accuracy']:.4f}"
        )
    for against in evaluate.BASELINES:
        d = chain["bootstrap"]["vs"][against]["cohort"]["log_loss"]
        lines.append(
            f"cohort minus {against}, log loss: {d['estimate']:.4f}"
            f" (95% interval {d['lower']:.4f} to {d['upper']:.4f})"
        )
    for year, res in block["chain"]["multistep"].items():
        row = res["rows"]["all"]
        lines.append(
            f"multi-step origin {year}: n {row['n']}, poor {row['n_poor']},"
            f" brier {num(row['brier'], '.4f')}"
        )
    return lines


def run_evaluate(
    raw: str,
    sample: float,
    out: str,
    sources: dict[int, fetch.Source] | None = None,
) -> int:
    try:
        panel.check_sample(sample)
        zips = find_zips(Path(raw))
        target = Path(out)
        hashes = {y: fetch.verify_file(y, p, sources) for y, p in zips.items()}
        result = nbi.apply_gate([fetch.gate_file(y, p) for y, p in zips.items()])
        print(result.summary())
        if not result.kept:
            raise fetch.FetchError(
                "no year passed the layout gate. Run bridgeplan fetch again."
            )
        zips = {y: zips[y] for y in result.kept}
        built = columnar.build_panel(zips, sample)
        need = max(measured.FULL_SETTINGS.origins) + evaluate.HORIZON
        if len(built) == 0 or int(built.year.max()) < need:
            raise measured.MeasuredError(
                f"the panel has no inspections in {need}."
                " Run bridgeplan fetch for 2000 to 2025 first."
            )
        settings = measured.FULL_SETTINGS
        found = sorted(set(settings.origins) | set(settings.multi_origins))
        early = {o: columnar.build_panel(zips, sample, o) for o in found}
        block = measured.compute(built, settings, early)
        block["inputs"] = {
            "sample": sample,
            "years": sorted(zips),
            "sha256": {str(y): hashes[y] for y in sorted(zips)},
        }
        target.mkdir(parents=True, exist_ok=True)
        cache.check_target(target / "results.json", zips.values())
        (target / "results.json").write_text(measured.dump(block), encoding="ascii")
    except (
        fetch.FetchError,
        cache.CacheError,
        measured.MeasuredError,
        ValueError,
    ) as e:
        print(f"bridgeplan evaluate: {shown(e, MESSAGE_LIMIT)}", file=sys.stderr)
        return EVALUATE_ERROR
    except OSError as e:
        print(
            f"bridgeplan evaluate: {shown(e, MESSAGE_LIMIT)}."
            " Run bridgeplan evaluate again.",
            file=sys.stderr,
        )
        return EVALUATE_ERROR
    for line in summary_lines(block):
        print(line)
    print(f"wrote {shown(target / 'results.json')}")
    return YEAR_DROPPED if result.dropped else 0


def plan_lines(result: outputs.AnalysisResult) -> list[str]:
    lines = [
        f"{r.metrics.method:<17} avoided {r.metrics.avoided:.6g}"
        f" per dollar {r.metrics.per_dollar:.6g} treated {r.metrics.treated}"
        for r in result.rows
    ]
    m = result.milp
    lines.append(
        f"solver {m.status}, gap {m.gap:.3g}, LP bound {outputs.lp_bound_text(m)},"
        f" fractional bridges {outputs.fractional_text(m)}, step {m.step}"
    )
    return lines


def gated_zips(
    zips: dict[int, Path], sources: dict[int, fetch.Source] | None = None
) -> tuple[dict[int, Path], nbi.GateResult]:
    """Hash check and layout gate; the zips that passed."""
    for y, p in zips.items():
        fetch.verify_file(y, p, sources)
    result = nbi.apply_gate([fetch.gate_file(y, p) for y, p in zips.items()])
    print(result.summary())
    if not result.kept:
        raise fetch.FetchError(
            "no year passed the layout gate. Run bridgeplan fetch again."
        )
    return {y: zips[y] for y in result.kept}, result


def run_plan(
    raw: str,
    sample: float,
    seed: int,
    level: float,
    out: str,
    sources: dict[int, fetch.Source] | None = None,
) -> int:
    try:
        panel.check_sample(sample)
        assumed = replace(load_assumptions(), plan_sample=sample, seed=seed)
        plan_run.check_inputs(assumed, level)
        zips = find_zips(Path(raw))
        target = Path(out)
        outputs.check_folder(target)
        zips, result = gated_zips(zips, sources)
        data = columnar.build_panel(zips, sample)
        costs = plan_inputs.load_unit_costs()
        found = plan_run.run_analysis(data, assumed, level, costs)
        outputs.write_analysis(target, found)
    except (fetch.FetchError, outputs.OutputError, ValueError) as e:
        print(f"bridgeplan plan: {shown(e, MESSAGE_LIMIT)}", file=sys.stderr)
        return PLAN_ERROR
    except OSError as e:
        print(
            f"bridgeplan plan: {shown(e, MESSAGE_LIMIT)}. Some files may have been"
            " written. Run bridgeplan plan again: it replaces the four files and"
            " keeps an existing README.txt.",
            file=sys.stderr,
        )
        return PLAN_ERROR
    except Exception as e:
        print(
            f"bridgeplan plan: stopped by {type(e).__name__}:"
            f" {shown(e, MESSAGE_LIMIT)}. Some files may have been written."
            " Run bridgeplan plan again.",
            file=sys.stderr,
        )
        return PLAN_ERROR
    for line in plan_lines(found):
        print(line)
    print(f"wrote {shown(target)}")
    return YEAR_DROPPED if result.dropped else 0


def report_problems(problems: Sequence[str]) -> int:
    for p in problems[:MAX_PROBLEMS]:
        print(f"bridgeplan reproduce: {shown(p, MESSAGE_LIMIT)}", file=sys.stderr)
    if problems:
        print(
            f"bridgeplan reproduce: {len(problems)} values differ from measured.json",
            file=sys.stderr,
        )
        return REPRODUCE_FAILED
    return 0


def full_zips(
    raw: Path, sources: dict[int, fetch.Source] | None
) -> tuple[dict[int, Path], dict[int, str]]:
    """Every year from 2000 to 2025, hash checked and through the gate."""
    zips = find_zips(raw)
    years = range(fetch.FIRST_YEAR, fetch.LAST_YEAR + 1)
    missing = [y for y in years if y not in zips]
    if missing:
        raise fetch.FetchError(
            f"{len(missing)} year zips are missing in {shown(raw)}, the first is"
            f" {missing[0]}. Run bridgeplan fetch for 2000 to 2025 first."
        )
    hashes = {y: fetch.verify_file(y, p, sources) for y, p in zips.items()}
    result = nbi.apply_gate([fetch.gate_file(y, p) for y, p in zips.items()])
    print(result.summary())
    if result.dropped:
        raise fetch.FetchError(
            "the layout gate dropped a year, and the full run needs every year."
            " Run bridgeplan fetch again."
        )
    return zips, hashes


def progress(text: str) -> None:
    print(f"bridgeplan reproduce: {text}", file=sys.stderr, flush=True)


def run_full(
    raw: str,
    write: bool,
    sources: dict[int, fetch.Source] | None = None,
    path: Path | None = None,
    settings: full_run.FullSettings | None = None,
) -> int:
    target = path or measured.packaged_path()
    try:
        expected = full_run.load_file(target) if write else full_run.load_full(target)
        started = time.perf_counter()
        zips, hashes = full_zips(Path(raw), sources)
        block = full_run.compute(zips, hashes, settings, started=started, note=progress)
        if write:
            full_run.write_full(target, block)
    except (fetch.FetchError, measured.MeasuredError, ValueError) as e:
        print(f"bridgeplan reproduce: {shown(e, MESSAGE_LIMIT)}", file=sys.stderr)
        return REPRODUCE_FAILED
    except OSError as e:
        print(
            f"bridgeplan reproduce: {shown(e, MESSAGE_LIMIT)}."
            " Run bridgeplan reproduce again.",
            file=sys.stderr,
        )
        return REPRODUCE_FAILED
    for line in summary_lines(block):
        print(line)
    for line in full_run.summary_lines(block):
        print(line)
    if write:
        print(f"wrote the full block to {shown(target)}")
        return 0
    code = report_problems(full_run.compare_full(expected, block))
    if code == 0:
        print("measured.json matches the full run")
    return code


def run_reproduce(
    quick: bool, examples: str | None, raw: str | None, write: bool
) -> int:
    if quick and (raw is not None or write):
        print(
            "bridgeplan reproduce: --quick reads examples only."
            " Leave out --raw and --write, or leave out --quick.",
            file=sys.stderr,
        )
        return USAGE_ERROR
    if not quick and examples is not None:
        print(
            "bridgeplan reproduce: --examples is for --quick only."
            " Leave it out, or add --quick.",
            file=sys.stderr,
        )
        return USAGE_ERROR
    if not quick:
        return run_full(raw or "data/raw", write)
    folder = Path(examples or "examples")
    try:
        expected = measured.load_packaged()
        problems = measured.compare_blocks(expected, measured.ci_block(folder))
    except (measured.MeasuredError, OSError) as e:
        print(f"bridgeplan reproduce: {shown(e, MESSAGE_LIMIT)}", file=sys.stderr)
        return REPRODUCE_FAILED
    code = report_problems(problems)
    if code == 0:
        print("measured.json matches the examples run")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return run_fetch(args.years, args.out)
    if args.command == "build":
        return run_build(args.raw, args.sample, args.out)
    if args.command == "evaluate":
        return run_evaluate(args.raw, args.sample, args.out)
    if args.command == "plan":
        return run_plan(args.raw, args.sample, args.seed, args.budget_level, args.out)
    if args.command == "reproduce":
        return run_reproduce(args.quick, args.examples, args.raw, args.write)
    print(f"bridgeplan: unknown command {shown(args.command)}", file=sys.stderr)
    return UNKNOWN_COMMAND
