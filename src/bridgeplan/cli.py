import argparse
import sys
from collections.abc import Sequence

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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"bridgeplan {args.command}: not built yet", file=sys.stderr)
    return NOT_BUILT
