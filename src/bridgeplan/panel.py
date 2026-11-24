"""Panel of routine inspections and the transitions between them.

Complexity, with R records read, M kept rows and m transitions:
reading is O(R), dedup is O(M) with one dict, the final sort is O(M log M),
transitions are O(M) with array operations. Memory is O(M).
"""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bridgeplan import fetch, nbi
from bridgeplan.types import (
    NARROW,
    STATE_TYPE,
    STRUCTURE_TYPE,
    BoolArray,
    Counts,
    FloatArray,
    IntArray,
    Panel,
    SmallArray,
    TextArray,
    Transitions,
)

WORK_RULES = ("main", "any_rise", "items_only")
MIN_GAP_MONTHS = 6
MAX_GAP_MONTHS = 53
HIGHWAY_AT = nbi.FIELD_BY_NAME["record_type"].start - 1
INFO_REASONS = ("records", "read", "off_length_read")
DROP_REASONS = (
    "not_highway",
    "too_short",
    "not_sampled",
    "no_rating",
    "duplicate_in_file",
    "superseded",
)
YearCounts = defaultdict[int, Counter[str]]


class Row(NamedTuple):
    file_year: int
    year: int
    month: int
    rating: int
    culvert: int
    year_built: int
    reconstructed: int
    frequency: int
    material: int
    length: int
    deck_width: int
    approach_width: int
    nhs: int


RowKey = tuple[str, str, int]


def resolve_year(two_digits: int, file_year: int) -> int:
    return file_year - (file_year - two_digits) % 100


def lowest_rating(r: nbi.Record) -> tuple[int, int] | None:
    if r.culvert.isdigit():
        return int(r.culvert), 1
    rated = [int(x) for x in (r.deck, r.superstructure, r.substructure) if x.isdigit()]
    if not rated:
        return None
    return min(rated), 0


def key_hash(state: str, structure: str) -> int:
    data = f"{state}|{structure}".encode("latin-1", "replace")
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def in_sample(state: str, structure: str, rate: float) -> bool:
    if rate >= 1:
        return True
    return key_hash(state, structure) < int(rate * 2**64)


RATING_CHECKS = (
    "Item 58 deck",
    "Item 59 superstructure",
    "Item 60 substructure",
    "Item 62 culvert",
)


def rating_fields(r: nbi.Record) -> tuple[str, ...]:
    return (r.deck, r.superstructure, r.substructure, r.culvert)


def first_failure(r: nbi.Record, year: int) -> str | None:
    values = dict(zip(RATING_CHECKS, rating_fields(r), strict=True))
    for check in nbi.CHECKS:
        if check.name in values:
            ok = values[check.name] in tuple(nbi.RATING_CODES) + ("",)
        else:
            ok = check.test(r, year)
        if not ok:
            return f"invalid {check.name}"
    return None


def make_row(r: nbi.Record, file_year: int) -> Row | str:
    failed = first_failure(r, file_year)
    if failed:
        return failed
    found = lowest_rating(r)
    if found is None:
        return "no_rating"
    parsed = nbi.parse_mmyy(r.inspection)
    assert parsed is not None
    month, two_digits = parsed
    return Row(
        file_year,
        resolve_year(two_digits, file_year),
        month,
        found[0],
        found[1],
        r.year_built or 0,
        r.reconstructed or 0,
        r.frequency or 0,
        int(r.material),
        r.length or 0,
        r.deck_width or 0,
        r.approach_width or 0,
        int(r.nhs),
    )


def merge(
    latest: MutableMapping[RowKey, Row],
    key: RowKey,
    row: Row,
    counts: YearCounts,
) -> None:
    old = latest.get(key)
    if old is not None:
        if old.file_year == row.file_year:
            counts[row.file_year]["duplicate_in_file"] += 1
        else:
            counts[old.file_year]["superseded"] += 1
            if old.rating != row.rating:
                counts[row.file_year]["correction"] += 1
    latest[key] = row


class Scanned(NamedTuple):
    state: str
    structure: str
    when: int
    row: Row | None


def scan_year(
    year: int,
    lines: Iterable[bytes],
    sample: float,
    counts: YearCounts,
) -> Iterator[Scanned]:
    """Yield rows."""
    c = counts[year]
    want = nbi.expected_length(year)
    for raw in lines:
        line = raw.rstrip(b"\r\n")
        if not line:
            continue
        c["records"] += 1
        if line[HIGHWAY_AT : HIGHWAY_AT + 1] != b"1":
            c["not_highway"] += 1
            continue
        if len(line) < nbi.LAST_POSITION:
            c["too_short"] += 1
            continue
        record = nbi.parse_prefix(line)
        if not in_sample(record.state, record.structure, sample):
            c["not_sampled"] += 1
            continue
        row = make_row(record, year)
        if isinstance(row, str):
            c[row] += 1
            parsed = nbi.parse_mmyy(record.inspection)
            if parsed is not None:
                when = resolve_year(parsed[1], year) * 12 + parsed[0]
                yield Scanned(record.state, record.structure, when, None)
            continue
        c["read"] += 1
        blanks = sum(1 for x in rating_fields(record) if x == "")
        if blanks:
            c["blank_rating"] += blanks
        if len(line) != want:
            c["off_length_read"] += 1
        yield Scanned(record.state, record.structure, row.year * 12 + row.month, row)


def read_year(
    year: int,
    lines: Iterable[bytes],
    sample: float,
    latest: MutableMapping[RowKey, Row],
    counts: YearCounts,
) -> None:
    for item in scan_year(year, lines, sample, counts):
        key = (item.state, item.structure, item.when)
        if item.row is None:
            old = latest.get(key)
            if old is not None and old.file_year < year:
                counts[year]["later_version_dropped"] += 1
        else:
            merge(latest, key, item.row, counts)


def freeze(counts: YearCounts) -> Counts:
    return Counts({y: dict(c) for y, c in sorted(counts.items())})


def key_arrays(names: Iterable[tuple[str, str]]) -> tuple[TextArray, TextArray]:
    pairs = [(s.encode("latin-1"), t.encode("latin-1")) for s, t in names]
    states = np.array([s for s, _ in pairs], dtype=STATE_TYPE)
    structures = np.array([t for _, t in pairs], dtype=STRUCTURE_TYPE)
    return states, structures


def empty_panel(sample: float, max_file_year: int | None, counts: Counts) -> Panel:
    return from_columns(
        [],
        {name: np.zeros(0, dtype=t) for name, t in NARROW.items()},
        counts,
        sample,
        max_file_year,
    )


def from_columns(
    names: Iterable[tuple[str, str]],
    columns: dict[str, SmallArray],
    counts: Counts,
    sample: float,
    max_file_year: int | None,
) -> Panel:
    states, structures = key_arrays(names)
    return Panel(
        key_state=states,
        key_structure=structures,
        counts=counts,
        sample=sample,
        max_file_year=max_file_year,
        **columns,
    )


def panel_from_rows(
    latest: MutableMapping[RowKey, Row],
    counts: Counts,
    sample: float,
    max_file_year: int | None,
) -> Panel:
    """Build the arrays and clear latest to keep peak memory low."""
    if not latest:
        return empty_panel(sample, max_file_year, counts)
    order = sorted(latest)
    rows = [latest[k] for k in order]
    latest.clear()
    names: list[tuple[str, str]] = []
    ids: list[int] = []
    for k in order:
        if not names or names[-1] != (k[0], k[1]):
            names.append((k[0], k[1]))
        ids.append(len(names) - 1)
    del order
    columns: dict[str, SmallArray] = {"bridge": np.array(ids, dtype=NARROW["bridge"])}
    del ids
    table = np.array(rows, dtype=np.int64)
    del rows
    for i, name in enumerate(Row._fields):
        if name in NARROW:
            columns[name] = table[:, i].astype(NARROW[name])
    del table
    return from_columns(names, columns, counts, sample, max_file_year)


def check_sample(sample: float) -> None:
    if not 0 < sample <= 1:
        raise ValueError(
            f"sample must be above 0 and at most 1, got {sample}."
            " Use a value such as 0.1 for 10 percent of bridges."
        )


def pick_years(raw: Mapping[int, Path], max_file_year: int | None) -> list[int]:
    return sorted(y for y in raw if max_file_year is None or y <= max_file_year)


def build_panel(
    raw: Mapping[int, Path],
    sample: float = 0.10,
    max_file_year: int | None = None,
) -> Panel:
    """Build the panel from the yearly zips in raw.

    Pass only years that passed the layout gate. The zips are trusted as
    written by fetch, which checks their sha256 against sources.json. Callers
    that do not come through scripts/panel_counts.py should run
    fetch.verify_file on each zip first.
    """
    check_sample(sample)
    years = pick_years(raw, max_file_year)
    latest: dict[RowKey, Row] = {}
    counts: YearCounts = defaultdict(Counter)
    for year in years:
        read_year(year, fetch.read_lines(raw[year]), sample, latest, counts)
    return panel_from_rows(latest, freeze(counts), sample, max_file_year)


def tally(counts: YearCounts, reason: str, years: SmallArray) -> None:
    values, sizes = np.unique(years, return_counts=True)
    for y, n in zip(values.tolist(), sizes.tolist(), strict=True):
        counts[y][reason] += n


def wide(column: SmallArray) -> IntArray:
    return column.astype(np.int64)


def deck_area(
    length: SmallArray,
    deck_width: SmallArray,
    approach: SmallArray,
    culvert: SmallArray,
) -> FloatArray:
    """Square meters from Items 49 and 52, or 32 for a culvert with 52 at 0."""
    use_approach = (culvert != 0) & (deck_width == 0)
    width = np.where(use_approach, approach, deck_width)
    out: FloatArray = length.astype(np.float64) / 10 * (width.astype(np.float64) / 10)
    return out


def check_rule(rule: str) -> None:
    if rule not in WORK_RULES:
        raise ValueError(
            f"work rule must be one of {WORK_RULES}, got {rule!r}."
            " Use one of these names, such as 'main'."
        )


@dataclass(frozen=True)
class StartView:
    """Start side of the rows of a latest-file panel as known at an origin.

    begin has the rows of the latest panel, with the values of the panel built
    from files up to the origin where that panel has the inspection. usable is
    False for a row dated up to the origin that no file up to the origin had.
    """

    begin: Panel
    usable: BoolArray


def restrict_dates(latest: Panel, origin: int) -> Panel:
    """Rows of latest with an inspection date up to origin.

    A stand-in for a build with max_file_year=origin when the data has one
    version per inspection and no first-file year, as in examples/.
    """
    keep = latest.year.astype(np.int64) <= origin
    changes = {
        f.name: getattr(latest, f.name)[keep]
        for f in fields(latest)
        if f.name in NARROW
    }
    return replace(latest, max_file_year=origin, **changes)


def start_view(latest: Panel, early: Panel, origin: int) -> StartView:
    """Join early to latest on (bridge key, inspection month), as ADR 11 says."""
    later = latest.year.astype(np.int64) > origin
    if len(early) == 0:
        return StartView(latest, later)
    ids = {k: i for i, k in enumerate(latest.keys)}
    bridge_map = np.array([ids.get(k, -1) for k in early.keys], dtype=np.int64)
    mapped = bridge_map[early.bridge]
    span = 1 << 16
    wanted = mapped * span + early.months()
    have = latest.bridge.astype(np.int64) * span + latest.months()
    at = np.searchsorted(have, wanted)
    safe = np.minimum(at, max(len(have) - 1, 0))
    missing = len(have) == 0 or (mapped < 0).any() or (have[safe] != wanted).any()
    if missing:
        raise ValueError(
            "an inspection in the early panel is not in the latest panel."
            " Build both panels from the same files and sample."
        )
    changes = {}
    for f in fields(latest):
        if f.name in NARROW and f.name != "bridge":
            column = getattr(latest, f.name).copy()
            column[at] = getattr(early, f.name)
            changes[f.name] = column
    seen = np.zeros(len(latest), dtype=np.bool_)
    seen[at] = True
    return StartView(replace(latest, **changes), seen | later)


def pair_work(
    panel: Panel,
    start: IntArray,
    end: IntArray,
    rule: str = "main",
    begin: Panel | None = None,
) -> BoolArray:
    """Work flag for the pairs of panel rows start[i] and end[i].

    begin holds the start side when it differs from panel (see StartView).
    """
    check_rule(rule)
    first = panel if begin is None else begin
    rise = wide(panel.rating[end]) - wide(first.rating[start])
    items = (panel.year_built[end] != first.year_built[start]) | (
        panel.reconstructed[end] != first.reconstructed[start]
    )
    out: BoolArray = items
    if rule == "main":
        out = items | (rise >= 2)
    elif rule == "any_rise":
        out = items | (rise >= 1)
    return out


def transitions(
    panel: Panel, rule: str = "main", view: StartView | None = None
) -> Transitions:
    """Transitions of the panel. With a view, start-side fields are as of its origin.

    Pairs whose start inspection no file up to the origin had are dropped and
    counted as start_unseen in the year of the end inspection.
    """
    check_rule(rule)
    counts: YearCounts = defaultdict(Counter)
    first = panel if view is None else view.begin
    start = np.flatnonzero(panel.bridge[1:] == panel.bridge[:-1])
    if view is not None:
        unseen = ~view.usable[start]
        tally(counts, "start_unseen", panel.year[start + 1][unseen])
        start = start[~unseen]
    end = start + 1
    tally(counts, "pairs", panel.year[end])
    all_months = panel.months()
    months = all_months[end] - all_months[start]
    ok = (months >= MIN_GAP_MONTHS) & (months <= MAX_GAP_MONTHS)
    tally(counts, "gap_dropped", panel.year[end][~ok])
    start, end, months = start[ok], end[ok], months[ok]
    gap = (months - MIN_GAP_MONTHS) // 12 + 1
    work = pair_work(panel, start, end, rule, first)
    built = panel.year_built[end] != first.year_built[start]
    rebuilt = panel.reconstructed[end] != first.reconstructed[start]
    out = Transitions(
        rule=rule,
        bridge=wide(panel.bridge[start]),
        start_rating=wide(first.rating[start]),
        end_rating=wide(panel.rating[end]),
        gap=gap,
        start_year=wide(panel.year[start]),
        end_year=wide(panel.year[end]),
        culvert=wide(first.culvert[start]),
        material=wide(first.material[start]),
        year_built=wide(first.year_built[start]),
        frequency=wide(first.frequency[start]),
        work=work,
        new_built=built,
        new_reconstructed=rebuilt,
        deck_area=deck_area(
            first.length[start],
            first.deck_width[start],
            first.approach_width[start],
            first.culvert[start],
        ),
        nhs=wide(first.nhs[start]),
        state=panel.key_state[panel.bridge[start]],
        counts=Counts({}),
    )
    tally(counts, "from_zero_leaving", out.end_year[out.leaves_zero])
    tally(counts, "work_flagged", out.end_year[work])
    tally(counts, "gap_ok", out.end_year)
    frozen = Counts({y: dict(c) for y, c in sorted(counts.items())})
    return replace(out, counts=frozen)
