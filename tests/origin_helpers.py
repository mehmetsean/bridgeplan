import numpy as np

from bridgeplan import panel
from bridgeplan.types import NARROW, Counts, Panel

# bridge, year, month, rating, file year, built, rebuilt
Obs = tuple[int, int, int, int, int, int, int]


def obs(
    bridge: int,
    year: int,
    rating: int,
    file_year: int,
    month: int = 6,
    built: int = 1980,
    rebuilt: int = 0,
) -> Obs:
    return (bridge, year, month, rating, file_year, built, rebuilt)


def make(rows: list[Obs]) -> Panel:
    ordered = sorted(rows)
    cols = {
        "bridge": [r[0] for r in ordered],
        "year": [r[1] for r in ordered],
        "month": [r[2] for r in ordered],
        "rating": [r[3] for r in ordered],
        "file_year": [r[4] for r in ordered],
        "year_built": [r[5] for r in ordered],
        "reconstructed": [r[6] for r in ordered],
    }
    zero = [0] * len(ordered)
    for name in NARROW:
        cols.setdefault(name, zero)
    arrays = {k: np.array(v, dtype=NARROW[k]) for k, v in cols.items()}
    names = [("01", f"B{b}") for b in range(max(cols["bridge"]) + 1)]
    return panel.from_columns(names, arrays, Counts({}), 1.0, None)
