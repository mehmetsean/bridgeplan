import csv
from pathlib import Path

import numpy as np
import pytest

from bridgeplan.measured import read_examples
from bridgeplan.options import (
    PLAN_YEARS,
    REPLACE,
    base_budget,
    budgets,
    build_options,
    prune,
)
from bridgeplan.plan_inputs import latest_table, load_unit_costs, replace_cost
from plan_helpers import chain, down_matrix, effects, point

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def plain_latest() -> dict[tuple[str, str], tuple[int, int, int, int, int]]:
    """Plain csv."""
    out: dict[tuple[str, str], tuple[int, int, int, int, int]] = {}
    with (EXAMPLES / "panel_sample.csv").open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            when = int(row["year"]) * 12 + int(row["month"])
            if int(row["year"]) >= 2026:
                continue
            key = (row["state"], row["structure"])
            if key in out and out[key][0] > when:
                continue
            length, width, culvert = (
                int(row["length"]),
                int(row["deck_width"]),
                int(row["culvert"]),
            )
            if culvert and width == 0:
                width = int(row["approach_width"])
            out[key] = (when, int(row["rating"]), length, width, int(row["nhs"]))
    return out


def test_examples_table_matches_a_plain_reading() -> None:
    table = latest_table(read_examples(EXAMPLES), 2026)
    plain = plain_latest()
    assert len(table) == len(plain) > 0
    assert table.deck_area is not None
    area = sum(v[2] / 10 * (v[3] / 10) for v in plain.values())
    assert float(table.deck_area.sum()) == pytest.approx(area)
    assert (len(table), int((table.rating <= 4).sum())) == (2272, 281)
    assert float(table.deck_area.sum()) == pytest.approx(1270018.57, abs=0.01)
    assert sorted(table.rating.tolist()) == sorted(v[1] for v in plain.values())


def test_examples_plan_inputs() -> None:
    table = latest_table(read_examples(EXAMPLES), 2026)
    assert table.deck_area is not None
    assert table.nhs is not None
    assert table.state is not None
    costs = load_unit_costs()
    full = replace_cost(table.deck_area, costs, table.state, table.nhs)
    base = base_budget(full, table.rating)
    assert base > 0
    assert budgets(base, 1.0).sum() == pytest.approx(full[table.rating <= 4].sum())
    opts = build_options(
        chain(down_matrix(0.08)),
        table,
        effects(point(9), point(7)),
        costs,
        2026,
        10,
        0.68,
    )
    kept = prune(opts)
    assert len(opts) == len(table) * 2 * PLAN_YEARS
    assert (len(opts), len(kept)) == (45440, 44541)
    assert (kept.benefit > 0).all()
    assert (kept.cost > 0).all()
    best = np.zeros(len(table))
    np.maximum.at(best, kept.bridge, kept.benefit)
    assert (best > 0).sum() == len(np.unique(kept.bridge))
    replace_year_1 = (opts.action == REPLACE) & (opts.year == 1)
    assert opts.benefit[replace_year_1].sum() > 0
