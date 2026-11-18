"""Print per-year panel counts: records read, kept and dropped per reason.

Usage: python scripts/panel_counts.py folder years [sample]
Example: python scripts/panel_counts.py data/raw 2005,2024 0.1
The folder holds the zips, named like 2024.zip. Only aggregate counts print.
"""

import sys
from pathlib import Path

from bridgeplan import fetch, panel


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    folder = Path(argv[1])
    years = fetch.parse_years(argv[2])
    sample = float(argv[3]) if len(argv) > 3 else 0.10
    raw = {y: folder / f"{y}.zip" for y in years}
    missing = [str(p) for p in raw.values() if not p.is_file()]
    if missing:
        print(f"Missing {', '.join(missing)}. Run bridgeplan fetch first.")
        return 1
    result = panel.build_panel(raw, sample)
    print(f"sample {sample}, rows {len(result)}, bridges {len(result.keys)}")
    for line in result.counts.lines():
        print(line)
    tr = panel.transitions(result)
    print(f"transitions {len(tr)}, work flagged {int(tr.work.sum())}")
    for line in tr.counts.lines():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
