import dataclasses
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import panel
from bridgeplan.panel import Row, RowKey, YearCounts
from bridgeplan.types import Panel
from nbi_fixtures import bridge_line, write_zip

record = st.tuples(
    st.integers(0, 6),
    st.integers(1, 12),
    st.integers(14, 22),
    st.integers(0, 9),
)
one_file = st.lists(record, max_size=10)
files = st.dictionaries(st.integers(2017, 2023), one_file, min_size=1, max_size=5)


def to_lines(records: list[tuple[int, int, int, int]]) -> list[str]:
    return [bridge_line(str(s), f"{m:02d}{y:02d}", str(r)) for s, m, y, r in records]


def build(data: dict[int, list[tuple[int, int, int, int]]], **kw: object) -> Panel:
    with tempfile.TemporaryDirectory() as folder:
        raw: dict[int, Path] = {}
        for year, records in data.items():
            path = Path(folder) / f"{year}.zip"
            write_zip(path, to_lines(records))
            raw[year] = path
        return panel.build_panel(raw, **kw)  # type: ignore[arg-type]


def same(a: Panel, b: Panel) -> bool:
    for f in dataclasses.fields(Panel):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            if not np.array_equal(x, y):
                return False
        elif x != y:
            return False
    return True


@given(one_file)
def test_dedup_is_idempotent(records: list[tuple[int, int, int, int]]) -> None:
    lines = [t.encode("latin-1") for t in to_lines(records)]
    once: dict[RowKey, Row] = {}
    twice: dict[RowKey, Row] = {}
    counts: YearCounts = defaultdict(Counter)
    panel.read_year(2020, lines, 1.0, once, counts)
    panel.read_year(2020, lines, 1.0, twice, counts)
    panel.read_year(2020, lines, 1.0, twice, counts)
    assert once == twice


@settings(deadline=None, max_examples=40)
@given(files, st.integers(2017, 2023), one_file)
def test_later_file_never_changes_earlier_origin(
    data: dict[int, list[tuple[int, int, int, int]]],
    origin: int,
    extra: list[tuple[int, int, int, int]],
) -> None:
    early = {y: r for y, r in data.items() if y <= origin}
    longer = {**early, 2024: extra}
    longer.update({y: r for y, r in data.items() if y > origin})
    a = build(early, sample=1.0)
    b = build(longer, sample=1.0, max_file_year=origin)
    assert same(a, dataclasses.replace(b, max_file_year=None))


@settings(deadline=None, max_examples=40)
@given(
    st.lists(st.integers(0, 10**6), max_size=40, unique=True),
    st.floats(0.01, 1.0),
    st.floats(0.01, 1.0),
)
def test_sampling_subset(ids: list[int], r: float, s: float) -> None:
    low, high = min(r, s), max(r, s)
    keys = [("011", f"{i:015d}") for i in ids]
    small = {k for k in keys if panel.in_sample(*k, low)}
    big = {k for k in keys if panel.in_sample(*k, high)}
    full = {k for k in keys if panel.in_sample(*k, 1.0)}
    assert small <= big
    assert full == set(keys)
