"""Make or check the CI block of src/bridgeplan/measured.json.

Usage:
  python scripts/make_measured.py build [--examples examples] [--out PATH]
  python scripts/make_measured.py --check [--examples examples]

The block comes from examples/ only: EM runs a fixed 500 steps and the kappa
grid has 3 values. build keeps the full block of an existing file. Chain
values are compared within 1e-6 (AUC within 1e-4, since a tie that breaks
differently on another machine moves it by about 1e-5), panel counts and
baseline scores within 1e-9. --check reads examples/ and the json, so CI
needs no download. These numbers are regression values, not results.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import make_examples

from bridgeplan import full_run, measured
from bridgeplan.safe_text import shown

MAX_LINES = 25


def build(
    folder: Path, out: Path, ci: Callable[[Path], dict[str, Any]] = measured.ci_block
) -> int:
    problems = make_examples.check(folder)
    for p in problems:
        print(f"make_measured: {shown(p, 400)}", file=sys.stderr)
    if problems:
        return 1
    data = full_run.load_file(out) if out.exists() else {}
    data.update({"schema": measured.SCHEMA, "ci": ci(folder)})
    out.write_text(measured.dump(data), "ascii")
    print(f"wrote {shown(out)}")
    return 0


def check(
    folder: Path,
    path: Path | None = None,
    ci: Callable[[Path], dict[str, Any]] = measured.ci_block,
) -> int:
    problems = make_examples.check(folder)
    if not problems:
        expected = measured.load_packaged(path)
        problems = measured.compare_blocks(expected, ci(folder))
    for p in problems[:MAX_LINES]:
        print(f"make_measured: {shown(p, 400)}", file=sys.stderr)
    if len(problems) > MAX_LINES:
        print(f"make_measured: {len(problems) - MAX_LINES} more", file=sys.stderr)
    if problems:
        return 1
    print("measured.json matches the examples run")
    return 0


def main(
    argv: Sequence[str] | None = None,
    ci: Callable[[Path], dict[str, Any]] = measured.ci_block,
) -> int:
    parser = argparse.ArgumentParser(prog="make_measured")
    parser.add_argument("command", nargs="?", choices=["build"])
    parser.add_argument("--examples", default="examples")
    parser.add_argument("--out", default=str(measured.packaged_path()))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    folder = Path(args.examples)
    try:
        if args.check:
            return check(folder, Path(args.out), ci)
        if args.command != "build":
            parser.error("use build or --check")
        return build(folder, Path(args.out), ci)
    except (measured.MeasuredError, OSError) as e:
        print(f"make_measured: {shown(e, 400)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
