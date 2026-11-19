"""Columnar build."""

from array import array
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bridgeplan import fetch, panel
from bridgeplan.panel import YearCounts
from bridgeplan.types import NARROW, Panel, SmallArray

Column = NDArray[Any]
WHEN_SPAN = 1 << 16
CODES = {
    "kid": "i",
    "when": "i",
    "rating": "b",
    "culvert": "b",
    "year_built": "h",
    "reconstructed": "h",
    "frequency": "h",
    "material": "b",
    "length": "i",
    "deck_width": "h",
    "approach_width": "h",
    "nhs": "b",
    "file_year": "h",
    "valid": "b",
}
ROW_FIELDS = tuple(n for n in CODES if n not in ("kid", "when", "valid"))


class Columns:
    def __init__(self) -> None:
        self.data = {name: array(code) for name, code in CODES.items()}
        self.ids: dict[tuple[str, str], int] = {}

    def add(self, year: int, item: panel.Scanned) -> None:
        d = self.data
        d["kid"].append(
            self.ids.setdefault((item.state, item.structure), len(self.ids))
        )
        d["when"].append(item.when)
        row = item.row
        if row is None:
            for name in ROW_FIELDS:
                d[name].append(0)
            d["file_year"][-1] = year
        else:
            for name in ROW_FIELDS:
                d[name].append(getattr(row, name))
        d["valid"].append(row is not None)

    def take(self, name: str) -> Column:
        buffer = self.data.pop(name)
        return np.frombuffer(buffer, dtype=np.dtype(buffer.typecode))


def build_panel(
    raw: Mapping[int, Path],
    sample: float = 0.10,
    max_file_year: int | None = None,
) -> Panel:
    panel.check_sample(sample)
    cols = Columns()
    counts: YearCounts = defaultdict(Counter)
    for year in panel.pick_years(raw, max_file_year):
        for item in panel.scan_year(year, fetch.read_lines(raw[year]), sample, counts):
            cols.add(year, item)
    return finish(cols, counts, sample, max_file_year)


def finish(
    cols: Columns, counts: YearCounts, sample: float, max_file_year: int | None
) -> Panel:
    valid = cols.take("valid")
    if not valid.any():
        return panel.empty_panel(sample, max_file_year, panel.freeze(counts))
    names = list(cols.ids)
    cols.ids.clear()
    by_name = sorted(range(len(names)), key=names.__getitem__)
    rank = np.empty(len(names), dtype=np.int64)
    rank[by_name] = np.arange(len(names))
    when = cols.take("when")
    key = rank[cols.take("kid")] * WHEN_SPAN + when
    del rank
    order = np.argsort(key, kind="stable").astype(np.int32)
    s_key = key[order]
    del key
    s_valid = valid[order].astype(bool)
    del valid
    file_year = cols.take("file_year")
    s_year = file_year[order]
    rating = cols.take("rating")
    s_rating = rating[order]
    here = np.arange(len(order), dtype=np.int32)
    count_drops(counts, s_key, s_valid, s_year, s_rating, here)
    del s_year, s_rating
    valid_at = here[s_valid]
    del here, s_valid
    valid_key = s_key[valid_at]
    del s_key
    last = np.append(valid_key[1:] != valid_key[:-1], True)
    kept = order[valid_at[last]]
    kept_key = valid_key[last]
    del order, valid_at, valid_key, last
    wide = when[kept]
    del when
    year = (wide - 1) // 12
    columns: dict[str, SmallArray] = {
        "year": year.astype(NARROW["year"]),
        "month": (wide - 12 * year).astype(NARROW["month"]),
        "file_year": file_year[kept],
        "rating": rating[kept],
    }
    del wide, year, file_year, rating
    for name in list(cols.data):
        columns[name] = cols.take(name)[kept]
    del kept
    bridge_of = kept_key // WHEN_SPAN
    del kept_key
    new_bridge = np.append(True, bridge_of[1:] != bridge_of[:-1])
    used = bridge_of[new_bridge]
    del bridge_of
    columns["bridge"] = (np.cumsum(new_bridge, dtype=np.int32) - 1).astype(
        NARROW["bridge"]
    )
    kept_names = [names[by_name[i]] for i in used.tolist()]
    return panel.from_columns(
        kept_names, columns, panel.freeze(counts), sample, max_file_year
    )


def count_drops(
    counts: YearCounts,
    s_key: Column,
    s_valid: Column,
    s_year: Column,
    s_rating: Column,
    here: Column,
) -> None:
    last_valid = np.maximum.accumulate(np.where(s_valid, here, -1))
    failed = here[~s_valid]
    before = last_valid[failed]
    found = before >= 0
    same = s_key[np.where(found, before, 0)] == s_key[failed]
    older = s_year[np.where(found, before, 0)] < s_year[failed]
    panel.tally(counts, "later_version_dropped", s_year[failed][found & same & older])
    v = here[s_valid]
    pair = s_key[v][1:] == s_key[v][:-1]
    old, new = v[:-1][pair], v[1:][pair]
    same_file = s_year[old] == s_year[new]
    panel.tally(counts, "duplicate_in_file", s_year[new][same_file])
    panel.tally(counts, "superseded", s_year[old][~same_file])
    changed = ~same_file & (s_rating[old] != s_rating[new])
    panel.tally(counts, "correction", s_year[new][changed])
