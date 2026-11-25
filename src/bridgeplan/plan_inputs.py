import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bridgeplan.panel import deck_area
from bridgeplan.safe_text import shown
from bridgeplan.types import (
    BoolArray,
    BridgeTable,
    FloatArray,
    IntArray,
    Panel,
    TextArray,
)

__all__ = [
    "SQFT_PER_SQM",
    "UnitCosts",
    "deck_area",
    "has_cost",
    "latest_table",
    "load_unit_costs",
    "replace_cost",
    "sqft_of",
    "unit_cost",
]

SQFT_PER_SQM = 10.7639
COSTS_FILE = Path(__file__).parent / "data" / "fhwa_unit_costs_2025.csv"
HEADER = ["fips", "state", "nhs_usd_per_sqft", "non_nhs_usd_per_sqft"]


@dataclass(frozen=True)
class UnitCosts:
    """Cost rate."""

    names: dict[str, str]
    nhs: dict[str, int]
    non_nhs: dict[str, int]


def sqft_of(area_sqm: FloatArray) -> FloatArray:
    out: FloatArray = area_sqm * SQFT_PER_SQM
    return out


def cost_error(path: Path, line: int, why: str) -> ValueError:
    return ValueError(f"{shown(path.name)} line {line}: {why}")


def cost_number(path: Path, line: int, text: str) -> int:
    if not (text.isascii() and text.isdigit()) or int(text) == 0:
        raise cost_error(
            path, line, f"cost must be a positive whole number, got {shown(repr(text))}"
        )
    return int(text)


def load_unit_costs(path: Path = COSTS_FILE) -> UnitCosts:
    try:
        text = path.read_text(encoding="utf-8")
        rows = list(csv.reader(text.splitlines()))
    except (UnicodeDecodeError, csv.Error) as e:
        raise ValueError(f"{shown(path.name)}: cannot read as csv text ({e})") from e
    if not rows or rows[0] != HEADER:
        raise ValueError(f"{shown(path.name)}: header must be {','.join(HEADER)}")
    names: dict[str, str] = {}
    nhs: dict[str, int] = {}
    non_nhs: dict[str, int] = {}
    for line, row in enumerate(rows[1:], start=2):
        if len(row) != len(HEADER):
            raise cost_error(
                path, line, f"expected {len(HEADER)} cells, got {len(row)}"
            )
        fips = row[0]
        if len(fips) != 2 or not (fips.isascii() and fips.isdigit()):
            raise cost_error(
                path, line, f"fips must be two digits, got {shown(repr(fips))}"
            )
        if fips in names:
            raise cost_error(path, line, f"duplicate fips {fips}")
        names[fips] = row[1]
        nhs[fips] = cost_number(path, line, row[2])
        non_nhs[fips] = cost_number(path, line, row[3])
    if not names:
        raise ValueError(f"{shown(path.name)}: no data rows")
    return UnitCosts(names, nhs, non_nhs)


def has_cost(costs: UnitCosts, state: TextArray) -> BoolArray:
    """True where the state has a unit cost."""
    codes = np.unique(state)
    known = [bytes(c)[:2].decode("latin-1") in costs.names for c in codes]
    return np.isin(state, codes[np.array(known, dtype=bool)])


def unit_cost(costs: UnitCosts, state: TextArray, nhs: IntArray) -> FloatArray:
    """Unit cost."""
    out = np.zeros(len(state))
    for code in np.unique(state):
        fips = bytes(code)[:2].decode("latin-1")
        if fips not in costs.names:
            raise ValueError(f"no unit cost for state code {shown(repr(fips))}")
        rows = state == code
        out[rows] = np.where(nhs[rows] == 1, costs.nhs[fips], costs.non_nhs[fips])
    return out


def replace_cost(
    area_sqm: FloatArray, costs: UnitCosts, state: TextArray, nhs: IntArray
) -> FloatArray:
    """Replace cost."""
    out: FloatArray = sqft_of(area_sqm) * unit_cost(costs, state, nhs)
    return out


def latest_table(panel: Panel, before_year: int) -> BridgeTable:
    """Latest inspections."""
    rows = np.flatnonzero(panel.year < before_year)
    order = rows[np.lexsort((panel.months()[rows], panel.bridge[rows]))]
    ids = panel.bridge[order]
    last = order[np.concatenate([ids[1:] != ids[:-1], [True]])]
    wide = [
        c[last].astype(np.int64)
        for c in (
            panel.rating,
            panel.culvert,
            panel.material,
            panel.year_built,
            panel.year,
            panel.nhs,
        )
    ]
    area = deck_area(
        panel.length[last],
        panel.deck_width[last],
        panel.approach_width[last],
        panel.culvert[last],
    )
    return BridgeTable(
        rating=wide[0],
        culvert=wide[1],
        material=wide[2],
        year_built=wide[3],
        year=wide[4],
        deck_area=area,
        nhs=wide[5],
        state=panel.key_state[panel.bridge[last]],
    )
