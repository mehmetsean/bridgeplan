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


kinds = st.sampled_from(["good", "bad_deck", "route", "short", "no_rating", "blank"])
mixed = st.lists(st.tuples(record, kinds), max_size=12)


def mixed_lines(items: list[tuple[tuple[int, int, int, int], str]]) -> list[str]:
    out = []
    for (s, m, y, r), kind in items:
        extra = {
            "good": {},
            "bad_deck": {"deck": "X"},
            "route": {"record_type": "2"},
            "no_rating": {"deck": "N", "superstructure": "N", "substructure": "N"},
            "blank": {"deck": " ", "culvert": "5"},
            "short": {},
        }[kind]
        text = bridge_line(str(s), f"{m:02d}{y:02d}", str(r), **extra)
        out.append(text[:300] if kind == "short" else text)
    return out


@settings(deadline=None, max_examples=40)
@given(
    st.dictionaries(st.integers(2017, 2022), mixed, min_size=1, max_size=4),
    st.sampled_from([0.5, 1.0]),
)
def test_count_identities(
    data: dict[int, list[tuple[tuple[int, int, int, int], str]]], rate: float
) -> None:
    with tempfile.TemporaryDirectory() as folder:
        raw: dict[int, Path] = {}
        for year, items in data.items():
            path = Path(folder) / f"{year}.zip"
            write_zip(path, mixed_lines(items))
            raw[year] = path
        pn = panel.build_panel(raw, rate)
    tr = panel.transitions(pn)
    for year in data:
        c = pn.counts.by_year.get(year, {})
        invalid = sum(v for k, v in c.items() if k.startswith("invalid "))
        parts = ("not_highway", "too_short", "not_sampled", "no_rating", "read")
        assert c.get("records", 0) == invalid + sum(c.get(k, 0) for k in parts)
        kept = int((pn.file_year == year).sum())
        gone = c.get("duplicate_in_file", 0) + pn.counts.get(year, "superseded")
        assert c.get("read", 0) - gone == kept
        t = tr.counts.by_year.get(year, {})
        assert t.get("pairs", 0) == t.get("gap_dropped", 0) + t.get("gap_ok", 0)
