"""Make or check the examples/ sample.

Usage:
  python scripts/make_examples.py build RAW [--out examples] [--sample 0.0025]
  python scripts/make_examples.py --check [--out examples]

RAW is the folder with the pinned zips from bridgeplan fetch. build overwrites
existing files in the out folder and writes
panel_sample.csv, README.txt and manifest.json. --check reads only the files in
examples/ and the pins in sources.json, so CI needs no download.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from bridgeplan import cli, columnar, fetch, nbi, panel
from bridgeplan.safe_text import shown
from bridgeplan.types import Panel

SAMPLE = 0.0025
MAX_BYTES = 3_000_000
CSV_NAME = "panel_sample.csv"
README_NAME = "README.txt"
MANIFEST_NAME = "manifest.json"
FIELDS = (
    "year",
    "month",
    "rating",
    "culvert",
    "year_built",
    "reconstructed",
    "frequency",
    "material",
    "length",
    "deck_width",
    "approach_width",
    "nhs",
    "file_year",
)
HEADER = ("state", "structure", *FIELDS)
README = """bridgeplan examples

A 0.25 percent hash sample of bridges from the FHWA National Bridge Inventory
(NBI) yearly files, routine inspections only, with the fields the models use.
These are real public NBI records, not synthetic data.
Made by scripts/make_examples.py. manifest.json lists the sha256 of each file,
the row counts and the pinned source files. Check it with:
python scripts/make_examples.py --check

Source: FHWA National Bridge Inventory, https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm
The notice below covers bridgeplan's own work, not FHWA's data.
No license text was found on the FHWA pages. See DATA.md.
FHWA says the data may be corrected during the year and should not be used
for route clearance.

All rights reserved. You may view the code and run it to evaluate it. Commercial
use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan

Decision support only, not engineering, legal, tax, accounting, financial or
assurance advice. Not a bridge inspection, safety assessment or load rating.
No guarantee of compliance with any rule or of any result. Condition ratings
are inspector judgments from visual inspections. Forecasts are statistical,
are expected to be wrong for many single bridges, and rest on the assumptions
shown. Do not use for route clearance. Not affiliated with or endorsed by FHWA
or USDOT.
"""


class ExamplesError(Exception):
    pass


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(built: Panel, path: Path) -> int:
    keys = built.keys
    columns = [getattr(built, name).tolist() for name in FIELDS]
    bridge = built.bridge.tolist()
    with path.open("w", newline="", encoding="ascii") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(HEADER)
        for i, b in enumerate(bridge):
            out.writerow([keys[b].state, keys[b].structure, *(c[i] for c in columns)])
    return len(bridge)


def make_manifest(
    built: Panel,
    out: Path,
    rows: int,
    hashes: dict[int, str],
    sources: dict[int, fetch.Source],
) -> dict[str, object]:
    return {
        "schema": 1,
        "sample": built.sample,
        "rows": rows,
        "bridges": built.n_bridges,
        "years": sorted(hashes),
        "source": {
            str(y): {"url": sources[y].url, "sha256": hashes[y]} for y in sorted(hashes)
        },
        "files": {
            name: {
                "sha256": sha256_of(out / name),
                "bytes": (out / name).stat().st_size,
            }
            for name in (CSV_NAME, README_NAME)
        },
    }


def folder_bytes(out: Path) -> int:
    return sum(p.stat().st_size for p in out.iterdir() if p.is_file())


def build(
    raw: Path,
    out: Path,
    sample: float = SAMPLE,
    sources: dict[int, fetch.Source] | None = None,
) -> dict[str, object]:
    table = sources if sources is not None else fetch.load_sources()
    zips = cli.find_zips(raw)
    hashes = {y: fetch.verify_file(y, p, table) for y, p in zips.items()}
    result = nbi.apply_gate([fetch.gate_file(y, p) for y, p in zips.items()])
    if result.dropped:
        raise ExamplesError(f"the layout gate dropped years. {result.summary()}")
    built = columnar.build_panel(zips, sample)
    if not out.is_dir():
        raise ExamplesError(f"folder {shown(out)} does not exist. Create it first.")
    rows = write_csv(built, out / CSV_NAME)
    (out / README_NAME).write_text(README, encoding="ascii")
    manifest = make_manifest(built, out, rows, hashes, table)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    total = sum((out / n).stat().st_size for n in (CSV_NAME, README_NAME)) + len(text)
    if total > MAX_BYTES:
        (out / CSV_NAME).unlink()
        (out / README_NAME).unlink()
        raise ExamplesError(
            f"examples would be {total} bytes, over {MAX_BYTES}."
            " Use a smaller --sample. Nothing was kept."
        )
    (out / MANIFEST_NAME).write_text(text, encoding="ascii")
    return manifest


def count_rows(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f) - 1


def check(out: Path, sources: dict[int, fetch.Source] | None = None) -> list[str]:
    manifest_path = out / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"{manifest_path} is missing. Run make_examples.py build."]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
        files = manifest["files"]
        table = sources if sources is not None else fetch.load_sources()
        problems = check_files(out, manifest, files)
        problems += check_sources(manifest, table)
    except (ValueError, KeyError, TypeError, OSError, fetch.FetchError) as e:
        return [f"manifest is not readable: {e!r}. Run make_examples.py build."]
    return problems


def check_files(
    out: Path, manifest: dict[str, object], files: dict[str, object]
) -> list[str]:
    problems = []
    for name, entry in sorted(files.items()):
        if name not in (CSV_NAME, README_NAME) or Path(name).name != name:
            problems.append(f"{name} is not an allowed manifest file name")
            continue
        path = out / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif sha256_of(path) != entry["sha256"]:  # type: ignore[index]
            problems.append(f"{name} does not match its sha256")
    extra = {p.name for p in out.iterdir()} - set(files) - {MANIFEST_NAME}
    problems += [f"{name} is not in the manifest" for name in sorted(extra)]
    csv_path = out / CSV_NAME
    if csv_path.is_file() and count_rows(csv_path) != manifest["rows"]:
        problems.append(f"{CSV_NAME} row count differs from the manifest")
    total = folder_bytes(out)
    if total > MAX_BYTES:
        problems.append(f"examples are {total} bytes, over {MAX_BYTES}")
    if manifest["sample"] != SAMPLE:
        problems.append(f"sample is {manifest['sample']}, expected {SAMPLE}")
    return problems


def check_sources(
    manifest: dict[str, object], table: dict[int, fetch.Source]
) -> list[str]:
    problems = []
    for year, entry in manifest["source"].items():  # type: ignore[attr-defined]
        pin = table.get(int(year))
        if pin is None or pin.sha256 != entry["sha256"] or pin.url != entry["url"]:
            problems.append(f"source pin for {year} differs from sources.json")
    return problems


def main(
    argv: Sequence[str] | None = None,
    sources: dict[int, fetch.Source] | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="make_examples")
    parser.add_argument("command", nargs="?", choices=["build"])
    parser.add_argument("raw", nargs="?")
    parser.add_argument("--out", default="examples")
    parser.add_argument("--sample", type=float, default=SAMPLE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.check:
        problems = check(out, sources)
        for p in problems:
            print(f"make_examples: {shown(p, 400)}", file=sys.stderr)
        if not problems:
            print(f"{shown(out)} matches its manifest")
        return 1 if problems else 0
    if args.command != "build" or not args.raw:
        parser.error("use build RAW or --check")
    try:
        panel.check_sample(args.sample)
        manifest = build(Path(args.raw), out, args.sample, sources)
    except (fetch.FetchError, ExamplesError, ValueError, OSError) as e:
        print(f"make_examples: {shown(e, 400)}", file=sys.stderr)
        return 1
    print(f"wrote {shown(out)}: rows {manifest['rows']}, bridges {manifest['bridges']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
