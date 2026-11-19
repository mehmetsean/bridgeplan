import numpy as np

from bridgeplan import panel
from bridgeplan.types import NARROW, Counts, MarkovModel, Panel

# one row: bridge, year, month, rating, year_built, reconstructed
Rec = tuple[int, int, int, int, int, int]


def rec(
    bridge: int,
    year: int,
    rating: int,
    month: int = 6,
    built: int = 1980,
    rebuilt: int = 0,
) -> Rec:
    return (bridge, year, month, rating, built, rebuilt)


def make_panel(rows: list[Rec]) -> Panel:
    ordered = sorted(rows)
    n = len(ordered)
    cols = {
        "bridge": [r[0] for r in ordered],
        "year": [r[1] for r in ordered],
        "month": [r[2] for r in ordered],
        "rating": [r[3] for r in ordered],
        "year_built": [r[4] for r in ordered],
        "reconstructed": [r[5] for r in ordered],
    }
    zero = [0] * n
    for name in NARROW:
        cols.setdefault(name, zero)
    arrays = {k: np.array(v, dtype=NARROW[k]) for k, v in cols.items()}
    names = [("01", f"B{b}") for b in range(max(cols["bridge"]) + 1)]
    return panel.from_columns(names, arrays, Counts({}), 1.0, None)


def slide_model(down: float) -> MarkovModel:
    m = np.eye(10)
    for r in range(1, 10):
        m[r, r] = 1 - down
        m[r, r - 1] = down
    return MarkovModel(
        matrix=m,
        loglik=0.0,
        objective=0.0,
        iterations=0,
        converged=True,
        start_diff=0.0,
        n_used=0,
        n_left_zero=0,
        n_zero_prob=0,
    )
