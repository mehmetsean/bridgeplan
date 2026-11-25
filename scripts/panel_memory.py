"""Print rows and bytes per row of a panel build, measured with tracemalloc.

Usage: python scripts/panel_memory.py folder years sample [rows|columns]
Example: python scripts/panel_memory.py data/raw 2024 1.0
The build is columns (default) or rows, the reference path.
Each zip is checked against its pinned sha256 first. Only aggregate numbers print.
"""

import sys
import tracemalloc
from pathlib import Path

from bridgeplan import columnar, fetch, panel
from bridgeplan.safe_text import shown

METHODS = {"rows": panel.build_panel, "columns": columnar.build_panel}


def main(argv: list[str], sources: dict[int, fetch.Source] | None = None) -> int:
    if len(argv) not in (4, 5) or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        return run(Path(argv[1]), argv[2], argv[3], argv[4:], sources)
    except (fetch.FetchError, ValueError, OSError) as e:
        print(f"panel_memory: {shown(e, 400)}", file=sys.stderr)
        return 1


def run(
    folder: Path,
    years_text: str,
    sample_text: str,
    rest: list[str],
    sources: dict[int, fetch.Source] | None,
) -> int:
    years = fetch.parse_years(years_text)
    sample = float(sample_text)
    method = rest[0] if rest else "columns"
    if method not in METHODS:
        raise ValueError(
            f"build must be rows or columns, got {method!r}. Pass rows or columns."
        )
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
    tracemalloc.start()
    try:
        result = METHODS[method](raw, sample)
        kept, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rows = max(len(result), 1)
    print(f"rows={len(result)}")
    print(f"kept_bytes_per_row={round(kept / rows)}")
    print(f"peak_bytes_per_row={round(peak / rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
