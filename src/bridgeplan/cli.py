import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bridgeplan import cache, columnar, fetch, nbi, panel

NOT_BUILT = 2
FETCH_ERROR = 1
BUILD_ERROR = 1
YEAR_DROPPED = 3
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

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("raw")
    evaluate.add_argument("--out", default="eval/")

    plan = sub.add_parser("plan")
    plan.add_argument("panel")
    plan.add_argument("--budget-level", type=float, default=1.0)
    plan.add_argument("--plan-sample", type=float, default=0.05)
    plan.add_argument("--out", default="plan/")

    reproduce = sub.add_parser("reproduce")
    reproduce.add_argument("--quick", action="store_true")
    return parser


def run_fetch(years_text: str, out: str) -> int:
    try:
        files = fetch.fetch(fetch.parse_years(years_text), Path(out))
        for f in files:
            print(f"{f.year} {f.sha256} {f.zip_bytes} bytes")
        reports = [fetch.gate_file(f.year, f.path) for f in files]
    except fetch.FetchError as e:
        print(f"bridgeplan fetch: {e}", file=sys.stderr)
        return FETCH_ERROR
    result = nbi.apply_gate(reports)
    print(result.summary())
    return YEAR_DROPPED if result.dropped else 0


def find_zips(folder: Path) -> dict[int, Path]:
    if not folder.is_dir():
        raise fetch.FetchError(
            f"folder {folder} does not exist. Run bridgeplan fetch first."
        )
    found = {}
    for year in range(fetch.FIRST_YEAR, fetch.LAST_YEAR + 1):
        path = folder / f"{year}.zip"
        if path.is_file():
            found[year] = path
    if not found:
        raise fetch.FetchError(
            f"no year zips like 2024.zip in {folder}. Run bridgeplan fetch first."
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
        print(f"bridgeplan build: {e}", file=sys.stderr)
        return BUILD_ERROR
    except OSError as e:
        print(
            f"bridgeplan build: {e}. Check the folders and the free disk space,"
            " then run build again.",
            file=sys.stderr,
        )
        return BUILD_ERROR
    print(
        f"sample {sample}, {len(zips)} years, rows {len(built)},"
        f" bridges {len(built.keys)}"
    )
    print(f"wrote {target}")
    return YEAR_DROPPED if result.dropped else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return run_fetch(args.years, args.out)
    if args.command == "build":
        return run_build(args.raw, args.sample, args.out)
    print(f"bridgeplan {args.command}: not built yet", file=sys.stderr)
    return NOT_BUILT
