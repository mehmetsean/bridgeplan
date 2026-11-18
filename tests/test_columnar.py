import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import columnar, panel
from nbi_fixtures import bridge_line, make_line, write_zip
from panel_same import assert_same_everything


def write_all(files: dict[int, list[str]], folder: Path) -> dict[int, Path]:
    raw = {}
    for year, texts in files.items():
        raw[year] = folder / f"{year}.zip"
        write_zip(raw[year], texts)
    return raw


def both(
    files: dict[int, list[str]],
    folder: Path,
    sample: float = 1.0,
    max_file_year: int | None = None,
) -> None:
    raw = write_all(files, folder)
    a = panel.build_panel(raw, sample, max_file_year)
    b = columnar.build_panel(raw, sample, max_file_year)
    assert_same_everything(a, b)


def messy() -> dict[int, list[str]]:
    return {
        2018: [
            bridge_line("1", "0616", "6"),
            bridge_line("1", "0616", "5"),
            bridge_line("2", "0616", "7", culvert="4"),
            bridge_line("3", "0616", "7", deck=" "),
            make_line(300, record_type="2"),
            make_line(300),
            bridge_line("4", "0616", "6", deck="X"),
        ],
        2019: [
            bridge_line("1", "0616", "4"),
            bridge_line("1", "0618", "6"),
            bridge_line("2", "0616", "X", deck="X"),
            bridge_line("5", "0119", "6", year_built="1999"),
            bridge_line("6", "0119", "N", deck="N", superstructure="N"),
        ],
        2020: [
            bridge_line("1", "0618", "6"),
            bridge_line("1", "0620", "9"),
            bridge_line("1", "0620", "X", deck="X"),
            bridge_line("5", "0119", "6", reconstructed="2005"),
            bridge_line("7", "0125", "6"),
            bridge_line("7", "0620", "2"),
            bridge_line("2", "0616", "5", deck="X"),
        ],
    }


@pytest.mark.parametrize("sample", [1.0, 0.5])
def test_messy_files_match(tmp_path: Path, sample: float) -> None:
    both(messy(), tmp_path, sample)


@pytest.mark.parametrize("origin", [2018, 2019, 2020])
def test_origin_matches(tmp_path: Path, origin: int) -> None:
    both(messy(), tmp_path, max_file_year=origin)


def test_counts_cover_every_reason(tmp_path: Path) -> None:
    raw = write_all(messy(), tmp_path)
    c = columnar.build_panel(raw, 1.0).counts
    for reason in ("duplicate_in_file", "superseded", "correction"):
        assert c.total(reason) > 0
    assert c.total("later_version_dropped") > 0
    assert c.total("blank_rating") > 0
    assert c.total("too_short") > 0


def test_failure_after_valid_in_same_file_is_not_counted(tmp_path: Path) -> None:
    files = {
        2019: [bridge_line("1", "0618", "6")],
        2020: [bridge_line("1", "0618", "5"), bridge_line("1", "0618", "6", deck="X")],
    }
    raw = write_all(files, tmp_path)
    a = panel.build_panel(raw, 1.0)
    b = columnar.build_panel(raw, 1.0)
    assert a.counts.total("later_version_dropped") == 0
    assert b.counts.total("later_version_dropped") == 0
    assert_same_everything(a, b)


def test_empty_results_match(tmp_path: Path) -> None:
    both({2020: [make_line(300, record_type="2")], 2021: []}, tmp_path)
    both({2020: [bridge_line("1", "0618", "6", deck="X")]}, tmp_path)


def test_no_files_match() -> None:
    assert_same_everything(panel.build_panel({}), columnar.build_panel({}))


def test_bad_sample_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample must be"):
        columnar.build_panel({}, 0.0)


def test_stored_columns_are_small() -> None:
    cols = columnar.Columns()
    item = panel.Scanned("011", "1", 24000, None)
    cols.add(2020, item)
    sizes = {n: a.itemsize for n, a in cols.data.items()}
    assert sum(sizes.values()) <= 32


record = st.tuples(
    st.integers(0, 6),
    st.integers(1, 12),
    st.integers(14, 22),
    st.integers(0, 9),
    st.sampled_from(["good", "good", "bad_deck", "route", "short", "blank", "culvert"]),
)
one_file = st.lists(record, max_size=12)
files_strategy = st.dictionaries(st.integers(2017, 2022), one_file, max_size=5)


def to_line(item: tuple[int, int, int, int, str]) -> str:
    s, m, y, r, kind = item
    extra = {
        "good": {},
        "bad_deck": {"deck": "X"},
        "route": {"record_type": "2"},
        "short": {},
        "blank": {"deck": " "},
        "culvert": {"culvert": "5"},
    }[kind]
    text = bridge_line(str(s), f"{m:02d}{y:02d}", str(r), **extra)
    return text[:300] if kind == "short" else text


@settings(deadline=None, max_examples=60)
@given(
    files_strategy,
    st.sampled_from([0.5, 1.0]),
    st.one_of(st.none(), st.integers(2017, 2022)),
)
def test_random_files_match(
    data: dict[int, list[tuple[int, int, int, int, str]]],
    sample: float,
    origin: int | None,
) -> None:
    files = {y: [to_line(i) for i in items] for y, items in data.items()}
    with tempfile.TemporaryDirectory() as folder:
        both(files, Path(folder), sample, origin)
