import ast
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from bridgeplan import panel
from bridgeplan.panel import Row, RowKey, YearCounts
from bridgeplan.types import (
    NARROW,
    STATE_TYPE,
    BridgeKey,
    Counts,
    Panel,
    class_of,
    gap_years,
)
from nbi_fixtures import bridge_line, make_line, write_zip

SRC = Path(__file__).resolve().parent.parent / "src" / "bridgeplan"


def lines_of(*texts: str) -> list[bytes]:
    return [t.encode("latin-1") + b"\r\n" for t in texts]


def read(
    year: int, texts: list[str], sample: float = 1.0
) -> tuple[dict[RowKey, Row], YearCounts]:
    latest: dict[RowKey, Row] = {}
    counts: YearCounts = defaultdict(Counter)
    panel.read_year(year, lines_of(*texts), sample, latest, counts)
    return latest, counts


def build(
    files: dict[int, list[str]],
    tmp: Path,
    sample: float = 1.0,
    max_file_year: int | None = None,
) -> Panel:
    raw = {}
    for year, texts in files.items():
        path = tmp / f"{year}.zip"
        write_zip(path, texts)
        raw[year] = path
    return panel.build_panel(raw, sample, max_file_year)


def one_row(text: str, year: int = 2020) -> Row:
    latest, _ = read(year, [text])
    assert len(latest) == 1
    return next(iter(latest.values()))


@pytest.mark.parametrize(
    "length,kept,reason",
    [
        (445, 1, None),
        (432, 1, None),
        (374, 1, None),
        (373, 0, "too_short"),
    ],
)
def test_length_floor(length: int, kept: int, reason: str | None) -> None:
    latest, counts = read(2020, [make_line(445)[:length]])
    assert len(latest) == kept
    if reason:
        assert counts[2020][reason] == 1


def test_not_highway_is_dropped_first() -> None:
    texts = [make_line(445, record_type="2"), make_line(300, record_type="2")]
    latest, counts = read(2020, texts)
    assert latest == {}
    assert counts[2020]["not_highway"] == 2
    assert counts[2020]["too_short"] == 0


def test_off_length_counted_but_kept() -> None:
    _, counts = read(2005, [make_line(432), make_line(427)])
    assert counts[2005]["off_length_read"] == 1
    assert counts[2005]["read"] == 2


@pytest.mark.parametrize(
    "values,reason",
    [
        ({"state": "991"}, "invalid Item 1 state code"),
        ({"year_built": "1200"}, "invalid Item 27 year built"),
        ({"year_built": "2099"}, "invalid Item 27 year built"),
        ({"deck": "X"}, "invalid Item 58 deck"),
        ({"inspection": "1323"}, "invalid Item 90 inspection date"),
        ({"nhs": "9"}, "invalid Item 104 NHS"),
        ({"frequency": "ab"}, "invalid Item 91 frequency"),
        ({"structure": ""}, "invalid Item 8 structure number"),
    ],
)
def test_field_check_drops(values: dict[str, str], reason: str) -> None:
    latest, counts = read(2020, [make_line(**values)])
    assert latest == {}
    assert counts[2020][reason] == 1


@pytest.mark.parametrize(
    "deck,sup,sub,cul,want,is_culvert",
    [
        ("7", "6", "5", "N", 5, 0),
        ("7", "N", "8", "N", 7, 0),
        ("0", "9", "9", "N", 0, 0),
        ("N", "N", "N", "4", 4, 1),
        ("N", "N", "N", "9", 9, 1),
        ("8", "8", "8", "6", 6, 1),
    ],
)
def test_lowest_rating(
    deck: str, sup: str, sub: str, cul: str, want: int, is_culvert: int
) -> None:
    row = one_row(
        make_line(deck=deck, superstructure=sup, substructure=sub, culvert=cul)
    )
    assert (row.rating, row.culvert) == (want, is_culvert)


def test_no_rating_dropped_and_counted() -> None:
    text = make_line(deck="N", superstructure="N", substructure="N", culvert="N")
    latest, counts = read(2020, [text])
    assert latest == {}
    assert counts[2020]["no_rating"] == 1


@pytest.mark.parametrize(
    "two,file_year,want",
    [
        (99, 2000, 1999),
        (0, 2000, 2000),
        (5, 2005, 2005),
        (6, 2005, 1906),
        (24, 2025, 2024),
        (25, 2025, 2025),
        (26, 2025, 1926),
        (0, 2025, 2000),
    ],
)
def test_resolve_year(two: int, file_year: int, want: int) -> None:
    assert panel.resolve_year(two, file_year) == want


def test_class_of_bands() -> None:
    assert [class_of(r) for r in (0, 4, 5, 6, 7, 9)] == [
        "poor",
        "poor",
        "fair",
        "fair",
        "good",
        "good",
    ]


def test_dedup_latest_file_wins(tmp_path: Path) -> None:
    files = {
        2020: [bridge_line("1", "0618", "7")],
        2021: [bridge_line("1", "0618", "7")],
        2022: [bridge_line("1", "0618", "6"), bridge_line("1", "0620", "6")],
    }
    p = build(files, tmp_path)
    assert len(p) == 2
    assert p.file_year.tolist() == [2022, 2022]
    assert p.rating.tolist() == [6, 6]
    assert p.counts.get(2020, "superseded") == 1
    assert p.counts.get(2021, "superseded") == 1
    assert p.counts.get(2022, "correction") == 1
    assert p.counts.get(2021, "correction") == 0


def test_max_file_year_view(tmp_path: Path) -> None:
    files = {
        2020: [bridge_line("1", "0618", "7")],
        2022: [bridge_line("1", "0618", "5")],
    }
    early = build(files, tmp_path, max_file_year=2021)
    late = build(files, tmp_path)
    assert early.rating.tolist() == [7]
    assert early.file_year.tolist() == [2020]
    assert early.counts.total("correction") == 0
    assert late.rating.tolist() == [5]
    key = BridgeKey("011", "1".rjust(15, "0"))
    assert (key, 2018 * 12 + 6) in early.lookup()
    assert early.lookup().keys() == late.lookup().keys()


def test_duplicate_in_file_counted() -> None:
    texts = [bridge_line("1", "0620", "7"), bridge_line("1", "0620", "6")]
    latest, counts = read(2021, texts)
    assert len(latest) == 1
    assert next(iter(latest.values())).rating == 6
    assert counts[2021]["duplicate_in_file"] == 1
    assert counts[2021]["correction"] == 0


def test_bad_sample_rate() -> None:
    for rate in (0.0, -1.0, 1.5):
        with pytest.raises(ValueError, match="sample"):
            panel.build_panel({}, sample=rate)


def test_year_without_layout() -> None:
    with pytest.raises(ValueError, match="layout"):
        read(1999, [])


KEYS = [("011", f"{i:015d}") for i in range(40)]
PINNED_HALF = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    12,
    13,
    14,
    15,
    18,
    19,
    22,
    23,
    25,
    31,
    33,
    34,
    35,
    36,
    39,
]


def test_sampling_pinned_keys() -> None:
    kept = [i for i, (s, t) in enumerate(KEYS) if panel.in_sample(s, t, 0.5)]
    assert kept == PINNED_HALF


def test_key_hash_pinned() -> None:
    assert panel.key_hash("011", "0" * 15) == 0x1DB75BA57CA443E8


def test_sampling_extremes() -> None:
    assert all(panel.in_sample(s, t, 1.0) for s, t in KEYS)
    assert not any(panel.in_sample(s, t, 1e-12) for s, t in KEYS)


def mixed_panel(tmp: Path) -> Panel:
    texts = [
        bridge_line("1", "0618", "7"),
        bridge_line("1", "0620", "7"),
        bridge_line("1", "0521", "6", year_built="1975"),
        bridge_line("2", "0120", "5"),
        bridge_line("2", "0722", "5"),
        bridge_line("2", "0622", "3"),
    ]
    return build({2022: texts}, tmp)


def test_one_row_per_inspection_sorted(tmp_path: Path) -> None:
    p = mixed_panel(tmp_path)
    assert len(p) == 6
    assert p.bridge.tolist() == [0, 0, 0, 1, 1, 1]
    assert p.months().tolist() == sorted(p.months().tolist()[:3]) + [
        2020 * 12 + 1,
        2022 * 12 + 6,
        2022 * 12 + 7,
    ]


GAP_TABLE = [
    (5, None),
    (6, 1),
    (17, 1),
    (18, 2),
    (29, 2),
    (30, 3),
    (41, 3),
    (42, 4),
    (53, 4),
    (54, None),
    (100, None),
]


@pytest.mark.parametrize("months,want", GAP_TABLE)
def test_gap_buckets(months: int, want: int | None) -> None:
    start = 2010 * 12 + 1
    end = start + months
    y, m = divmod(end - 1, 12)
    texts = [
        bridge_line("1", "0110"),
        bridge_line("1", f"{m + 1:02d}{y % 100:02d}"),
    ]
    latest, _ = read(2025, texts)
    pn = panel.panel_from_rows(latest, Counts({}), 1.0, None)
    tr = panel.transitions(pn)
    assert gap_years(months) == want
    if want is None:
        assert len(tr) == 0
        assert tr.counts.total("gap_dropped") == 1
    else:
        assert tr.gap.tolist() == [want]
        assert tr.counts.total("gap_dropped") == 0


def make_pair(first: dict[str, str], second: dict[str, str], r1: str, r2: str) -> Panel:
    texts = [
        bridge_line("1", "0620", r1, **first),
        bridge_line("1", "0621", r2, **second),
    ]
    latest, _ = read(2021, texts)
    return panel.panel_from_rows(latest, Counts({}), 1.0, None)


WORK_CASES: list[
    tuple[str, dict[str, str], dict[str, str], str, str, tuple[bool, bool, bool]]
] = [
    ("rise 0", {}, {}, "7", "7", (False, False, False)),
    ("rise 1", {}, {}, "6", "7", (False, True, False)),
    ("rise 2", {}, {}, "5", "7", (True, True, False)),
    ("fall", {}, {}, "7", "3", (False, False, False)),
    ("item 27", {}, {"year_built": "2020"}, "7", "7", (True, True, True)),
    ("item 106", {}, {"reconstructed": "2020"}, "7", "6", (True, True, True)),
]


@pytest.mark.parametrize("name,a,b,r1,r2,flags", WORK_CASES)
def test_work_flag_rules(
    name: str,
    a: dict[str, str],
    b: dict[str, str],
    r1: str,
    r2: str,
    flags: tuple[bool, bool, bool],
) -> None:
    pn = make_pair(a, b, r1, r2)
    got = tuple(bool(panel.transitions(pn, rule).work[0]) for rule in panel.WORK_RULES)
    assert got == flags, name


def test_unknown_work_rule() -> None:
    with pytest.raises(ValueError, match="work rule"):
        panel.transitions(make_pair({}, {}, "7", "7"), "bogus")


def test_leaves_zero_counted_not_dropped() -> None:
    pn = make_pair({}, {}, "0", "3")
    tr = panel.transitions(pn)
    assert len(tr) == 1
    assert tr.leaves_zero.tolist() == [True]
    assert tr.counts.total("from_zero_leaving") == 1
    stay = panel.transitions(make_pair({}, {}, "0", "0"))
    assert stay.leaves_zero.tolist() == [False]


def test_transition_start_side_features() -> None:
    pn = make_pair({"material": "5", "frequency": "12"}, {"frequency": "24"}, "7", "6")
    tr = panel.transitions(pn)
    assert (tr.material.tolist(), tr.frequency.tolist()) == ([5], [12])
    assert (tr.start_rating.tolist(), tr.end_rating.tolist()) == ([7], [6])
    assert (tr.start_year.tolist(), tr.end_year.tolist()) == ([2020], [2021])


def test_transitions_do_not_cross_bridges(tmp_path: Path) -> None:
    pn = mixed_panel(tmp_path)
    tr = panel.transitions(pn)
    assert set(tr.bridge.tolist()) <= {0, 1}
    assert len(tr) + tr.counts.total("gap_dropped") == 4


def test_empty_panel() -> None:
    pn = panel.panel_from_rows({}, Counts({}), 1.0, None)
    assert len(pn) == 0
    assert len(panel.transitions(pn)) == 0


def test_regression_small_zip(tmp_path: Path) -> None:
    f2019 = [
        bridge_line("1", "0617", "7"),
        bridge_line("2", "0317", "5"),
        bridge_line("3", "0117", "8", record_type="2"),
        make_line(445)[:300],
        bridge_line("4", "0117", "7", deck="X"),
    ]
    f2020 = [
        bridge_line("1", "0617", "7"),
        bridge_line("1", "0619", "6"),
        bridge_line("2", "0317", "4"),
        bridge_line("2", "0320", "3", reconstructed="2019"),
    ]
    p = build({2019: f2019, 2020: f2020}, tmp_path)
    names = [p.keys[b].structure[-1] for b in p.bridge.tolist()]
    assert names == ["1", "1", "2", "2"]
    assert p.rating.tolist() == [7, 6, 4, 3]
    assert p.counts.by_year[2019] == {
        "records": 5,
        "not_highway": 1,
        "too_short": 1,
        "read": 2,
        "superseded": 2,
        "invalid Item 58 deck": 1,
    }
    assert p.counts.get(2020, "correction") == 1
    tr = panel.transitions(p)
    assert tr.gap.tolist() == [2, 3]
    assert tr.work.tolist() == [False, True]
    assert tr.counts.total("work_flagged") == 1


def imports_of(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
            found.update(f"{node.module}.{a.name}" for a in node.names)
    return found


@pytest.mark.parametrize("name", ["nbi", "panel"])
def test_no_model_imports(name: str) -> None:
    banned = ("markov", "evaluate", "risk", "plan", "report", "highspy")
    for imported in imports_of(SRC / f"{name}.py"):
        parts = imported.split(".")
        assert not any(p in banned for p in parts), imported


def test_gap_helper_matches_types() -> None:
    for months in range(0, 80):
        ok = panel.MIN_GAP_MONTHS <= months <= panel.MAX_GAP_MONTHS
        assert (gap_years(months) is not None) == ok


def test_numpy_dtypes(tmp_path: Path) -> None:
    pn = mixed_panel(tmp_path)
    for name, dtype in NARROW.items():
        assert getattr(pn, name).dtype == dtype
    assert pn.key_state.dtype == STATE_TYPE
    tr = panel.transitions(pn)
    assert tr.start_rating.dtype == np.int64
    assert tr.gap.dtype == np.int64
    assert pn.months().dtype == np.int64


def test_narrow_widths_add_up_to_27_bytes() -> None:
    assert sum(t.itemsize for t in NARROW.values()) == 27


def test_month_arithmetic_does_not_overflow_int16() -> None:
    latest, _ = read(2025, [bridge_line("1", "1225")])
    pn = panel.panel_from_rows(latest, Counts({}), 1.0, None)
    assert pn.year.dtype == np.int16
    assert int(pn.months()[0]) == 2025 * 12 + 12


def test_not_sampled_counted() -> None:
    texts = [bridge_line(str(i), "0620") for i in range(40)]
    latest, counts = read(2020, texts, sample=0.5)
    assert len(latest) == len(PINNED_HALF)
    assert counts[2020]["not_sampled"] == 40 - len(PINNED_HALF)


def test_counts_helpers() -> None:
    c = Counts({2020: {"a": 2, "b": 1}, 2021: {"a": 3}})
    assert (c.get(2020, "a"), c.get(2019, "a"), c.total("a")) == (2, 0, 5)
    assert c.reasons() == ["a", "b"]
    assert c.lines() == ["2020: a=2, b=1", "2021: a=3"]


BLANK_CASES = [
    ("blank bridge fields, numeric culvert", " ", " ", " ", "4", 4, 1, 3),
    ("numeric bridge fields, blank culvert", "7", "6", "5", " ", 5, 0, 1),
    ("blank and N mix", " ", "N", " ", "8", 8, 1, 2),
    ("blank and numeric mix", " ", "6", "N", " ", 6, 0, 2),
    ("N and blank culvert", "N", "N", "7", " ", 7, 0, 1),
]


@pytest.mark.parametrize("name,deck,sup,sub,cul,rating,is_culvert,blanks", BLANK_CASES)
def test_blank_rating_is_not_applicable(
    name: str,
    deck: str,
    sup: str,
    sub: str,
    cul: str,
    rating: int,
    is_culvert: int,
    blanks: int,
) -> None:
    text = make_line(deck=deck, superstructure=sup, substructure=sub, culvert=cul)
    latest, counts = read(2020, [text])
    row = next(iter(latest.values()))
    assert (row.rating, row.culvert) == (rating, is_culvert), name
    assert counts[2020]["blank_rating"] == blanks, name


def test_all_blank_is_no_rating() -> None:
    text = make_line(deck=" ", superstructure=" ", substructure=" ", culvert=" ")
    latest, counts = read(2020, [text])
    assert latest == {}
    assert counts[2020]["no_rating"] == 1
    assert counts[2020]["blank_rating"] == 0


def test_later_version_dropped_keeps_earlier_row() -> None:
    latest: dict[RowKey, Row] = {}
    counts: YearCounts = defaultdict(Counter)
    panel.read_year(2020, lines_of(bridge_line("1", "0618", "7")), 1.0, latest, counts)
    bad = [
        bridge_line("1", "0618", "6", deck="X"),
        bridge_line("1", "0618", "N", culvert="N", deck="N"),
        bridge_line("1", "0418", "5", deck="X"),
    ]
    panel.read_year(2021, lines_of(*bad), 1.0, latest, counts)
    assert counts[2021]["later_version_dropped"] == 2
    assert counts[2021]["correction"] == 0
    assert len(latest) == 1
    assert next(iter(latest.values())).rating == 7
    assert next(iter(latest.values())).file_year == 2020


def test_later_version_dropped_not_counted_without_date() -> None:
    latest: dict[RowKey, Row] = {}
    counts: YearCounts = defaultdict(Counter)
    panel.read_year(2020, lines_of(bridge_line("1", "0618", "7")), 1.0, latest, counts)
    panel.read_year(
        2021, lines_of(bridge_line("1", "1318", deck="X")), 1.0, latest, counts
    )
    assert counts[2021]["later_version_dropped"] == 0


def test_start_side_features_culvert_and_age() -> None:
    texts = [
        bridge_line("1", "0620", "7", year_built="1960", material="1"),
        bridge_line(
            "1",
            "0621",
            "7",
            year_built="2020",
            material="2",
            deck="N",
            superstructure="N",
            substructure="N",
            culvert="7",
        ),
    ]
    latest, _ = read(2021, texts)
    tr = panel.transitions(panel.panel_from_rows(latest, Counts({}), 1.0, None))
    assert tr.culvert.tolist() == [0]
    assert tr.year_built.tolist() == [1960]
    assert tr.material.tolist() == [1]
    back = [texts[1].replace("0621", "0620"), texts[0].replace("0620", "0621")]
    latest, _ = read(2021, back)
    tr = panel.transitions(panel.panel_from_rows(latest, Counts({}), 1.0, None))
    assert tr.culvert.tolist() == [1]
    assert tr.year_built.tolist() == [2020]


def test_pair_counted_in_end_year() -> None:
    texts = [bridge_line("1", "1119", "7"), bridge_line("1", "0821", "7")]
    latest, _ = read(2021, texts)
    tr = panel.transitions(panel.panel_from_rows(latest, Counts({}), 1.0, None))
    assert tr.start_year.tolist() == [2019]
    assert tr.end_year.tolist() == [2021]
    assert tr.counts.by_year == {2021: {"pairs": 1, "gap_ok": 1}}


def test_future_two_digit_year_is_kept_and_its_pair_dropped() -> None:
    texts = [bridge_line("1", "0624", "7"), bridge_line("1", "0125", "7")]
    latest, counts = read(2024, texts)
    assert counts[2024]["read"] == 2
    pn = panel.panel_from_rows(latest, Counts({}), 1.0, None)
    assert sorted(pn.year.tolist()) == [1925, 2024]
    tr = panel.transitions(pn)
    assert len(tr) == 0
    assert tr.counts.by_year == {2024: {"pairs": 1, "gap_dropped": 1}}


def test_keys_are_not_in_repr() -> None:
    latest, _ = read(2020, [bridge_line("123", "0620")])
    pn = panel.panel_from_rows(latest, Counts({}), 1.0, None)
    assert "123" not in repr(pn)


def test_invalid_duplicate_in_same_file_is_not_a_later_version() -> None:
    texts = [bridge_line("1", "0618", "7"), bridge_line("1", "0618", "6", deck="X")]
    latest, counts = read(2020, texts)
    assert len(latest) == 1
    assert counts[2020]["later_version_dropped"] == 0


def test_transition_action_flags_and_deck_area() -> None:
    pn = make_pair({}, {"year_built": "2020"}, "7", "9")
    tr = panel.transitions(pn)
    assert (tr.new_built.tolist(), tr.new_reconstructed.tolist()) == ([True], [False])
    assert tr.deck_area.tolist() == pytest.approx([19.8 * 9.8])
    assert (tr.nhs.tolist(), tr.state.tolist()) == ([1], [b"011"])
    pn = make_pair({}, {"reconstructed": "2020"}, "6", "8")
    tr = panel.transitions(pn)
    assert (tr.new_built.tolist(), tr.new_reconstructed.tolist()) == ([False], [True])


def test_transition_culvert_deck_area_uses_approach_width() -> None:
    first = {"culvert": "5", "deck_width": "0000", "approach_width": "0085"}
    tr = panel.transitions(make_pair(first, {}, "5", "5"))
    assert tr.deck_area.tolist() == pytest.approx([19.8 * 8.5])


def test_non_culvert_with_zero_deck_width_has_zero_area() -> None:
    first = {"deck_width": "0000", "approach_width": "0085"}
    tr = panel.transitions(make_pair(first, {}, "5", "5"))
    assert tr.deck_area.tolist() == [0.0]


def test_culvert_with_deck_width_uses_deck_width() -> None:
    first = {"culvert": "5", "deck_width": "0098", "approach_width": "0085"}
    tr = panel.transitions(make_pair(first, {}, "5", "5"))
    assert tr.deck_area.tolist() == pytest.approx([19.8 * 9.8])


def test_culvert_with_zero_deck_width_uses_approach_width() -> None:
    first = {"culvert": "5", "deck_width": "0000", "approach_width": "0085"}
    tr = panel.transitions(make_pair(first, {}, "5", "5"))
    assert tr.deck_area.tolist() == pytest.approx([19.8 * 8.5])


def test_action_flags_when_items_go_down() -> None:
    pn = make_pair({"year_built": "2020"}, {"year_built": "2010"}, "7", "7")
    tr = panel.transitions(pn)
    assert (tr.new_built.tolist(), tr.new_reconstructed.tolist()) == ([True], [False])
    pn = make_pair({"reconstructed": "2020"}, {"reconstructed": "2010"}, "7", "7")
    tr = panel.transitions(pn)
    assert (tr.new_built.tolist(), tr.new_reconstructed.tolist()) == ([False], [True])
