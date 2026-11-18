"""Print rows and bytes per row of a panel build, measured with tracemalloc.

Usage: python scripts/panel_memory.py folder years sample
Example: python scripts/panel_memory.py data/raw 2024 1.0
Only aggregate numbers print.
"""

import sys
import tracemalloc
from pathlib import Path

from bridgeplan import fetch, panel


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        years = fetch.parse_years(argv[2])
        raw = {y: Path(argv[1]) / f"{y}.zip" for y in years}
        sample = float(argv[3])
        tracemalloc.start()
        result = panel.build_panel(raw, sample)
        kept, peak = tracemalloc.get_traced_memory()
    except (fetch.FetchError, ValueError, OSError) as e:
        print(f"panel_memory: {e}", file=sys.stderr)
        return 1
    finally:
        tracemalloc.stop()
    rows = max(len(result), 1)
    print(f"rows={len(result)}")
    print(f"kept_bytes_per_row={round(kept / rows)}")
    print(f"peak_bytes_per_row={round(peak / rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
