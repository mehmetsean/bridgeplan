import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bridgeplan import fetch, nbi

NOT_BUILT = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bridgeplan")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch")
    fetch.add_argument("--years", default="2000-2025")
    fetch.add_argument("--out", default="data/raw")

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
        return 1
    print(nbi.apply_gate(reports).summary())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return run_fetch(args.years, args.out)
    print(f"bridgeplan {args.command}: not built yet", file=sys.stderr)
    return NOT_BUILT
