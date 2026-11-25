"""Print build seconds and peak resident memory of a panel build.

Usage: python scripts/panel_time.py folder years sample [rows|columns]
Example: python scripts/panel_time.py data/raw 2000-2025 1.0 columns
Peak resident memory is for the whole process, so it includes Python and numpy.
Each zip is checked against its pinned sha256 first. Only aggregate numbers print.
"""

import resource
import sys
import time
from pathlib import Path

from bridgeplan import columnar, fetch, panel
from bridgeplan.safe_text import shown

METHODS = {"rows": panel.build_panel, "columns": columnar.build_panel}


def main(argv: list[str], sources: dict[int, fetch.Source] | None = None) -> int:
    if len(argv) not in (4, 5) or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        return run(Path(argv[1]), argv[2], float(argv[3]), argv[4:], sources)
    except (fetch.FetchError, ValueError, OSError) as e:
        print(f"panel_time: {shown(e, 400)}", file=sys.stderr)
        return 1


def run(
    folder: Path,
    years_text: str,
    sample: float,
    rest: list[str],
    sources: dict[int, fetch.Source] | None,
) -> int:
    method = rest[0] if rest else "columns"
    if method not in METHODS:
        raise ValueError(
            f"build must be rows or columns, got {method!r}. Pass rows or columns."
        )
    raw = {y: folder / f"{y}.zip" for y in fetch.parse_years(years_text)}
    missing = [str(p) for p in raw.values() if not p.is_file()]
    if missing:
        print(
            f"Missing {', '.join(missing)}. Run bridgeplan fetch first.",
            file=sys.stderr,
        )
        return 1
    for year, path in raw.items():
        fetch.verify_file(year, path, sources)
    start = time.perf_counter()
    result = METHODS[method](raw, sample)
    seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    print(f"rows={len(result)}")
    print(f"build_seconds={round(seconds)}")
    print(f"peak_rss_bytes={peak}")
    print(f"peak_rss_bytes_per_row={round(peak / max(len(result), 1))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
