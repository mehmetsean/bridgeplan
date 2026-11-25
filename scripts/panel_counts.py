"""Print per-year panel counts: records read, kept and dropped per reason.

Usage: python scripts/panel_counts.py folder years [sample [rows|columns]]
Example: python scripts/panel_counts.py data/raw 2005,2024 0.1
The folder holds the zips, named like 2024.zip. Only aggregate counts print.
The build is columns (default) or rows, the reference path; both print the same.
"""

import sys
from pathlib import Path

from bridgeplan import columnar, fetch, panel
from bridgeplan.safe_text import shown

METHODS = {"rows": panel.build_panel, "columns": columnar.build_panel}


def main(argv: list[str], sources: dict[int, fetch.Source] | None = None) -> int:
    if len(argv) < 3 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        return run(Path(argv[1]), argv[2], argv[3:], sources)
    except (fetch.FetchError, ValueError, OSError) as e:
        print(f"panel_counts: {shown(e, 400)}", file=sys.stderr)
        return 1


def run(
    folder: Path,
    years_text: str,
    rest: list[str],
    sources: dict[int, fetch.Source] | None,
) -> int:
    years = fetch.parse_years(years_text)
    sample = float(rest[0]) if rest else 0.10
    method = rest[1] if len(rest) > 1 else "columns"
    if method not in METHODS:
        raise ValueError(
            f"build must be rows or columns, got {method!r}. Pass rows or columns."
        )
    build = METHODS[method]
    raw = {y: folder / f"{y}.zip" for y in years}
    missing = [str(p) for p in raw.values() if not p.is_file()]
    if missing:
        print(
            f"Missing {', '.join(missing)}. Run bridgeplan fetch first.",
            file=sys.stderr,
        )
        return 1
    for year, path in raw.items():
        fetch.verify_file(year, path, sources)
    result = build(raw, sample)
    print(f"sample {sample}, rows {len(result)}, bridges {result.n_bridges}")
    for line in result.counts.lines():
        print(line)
    tr = panel.transitions(result)
    print(f"transitions {len(tr)}, work flagged {int(tr.work.sum())}")
    for line in tr.counts.lines():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
