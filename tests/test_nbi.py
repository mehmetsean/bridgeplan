from collections.abc import Iterable, Iterator

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bridgeplan import nbi
from nbi_fixtures import GOOD, POSITIONS, good_lines, make_line


def test_field_table_matches_the_format_page() -> None:
    assert {f.name for f in nbi.FIELDS} == set(POSITIONS)
    for f in nbi.FIELDS:
        assert (f.start, f.end) == POSITIONS[f.name], f.name


def test_field_table_has_no_overlaps() -> None:
    ordered = sorted(nbi.FIELDS, key=lambda f: f.start)
    for a, b in zip(ordered, ordered[1:], strict=False):
        assert a.end < b.start


@pytest.mark.parametrize(
    ("year", "length"),
    [(2000, 432), (2011, 432), (2012, 433), (2015, 433), (2016, 434)]
    + [(2017, 445), (2025, 445)],
)
def test_expected_length(year: int, length: int) -> None:
    assert nbi.expected_length(year) == length


@pytest.mark.parametrize("year", [1999, 2026])
def test_expected_length_outside_years(year: int) -> None:
    with pytest.raises(ValueError, match="no Coding Guide layout"):
        nbi.expected_length(year)


def test_parse_good_record() -> None:
    r = nbi.parse_record(make_line(), 2024)
    assert r.state == "011"
    assert r.structure == "000000000000123"
    assert r.record_type == "1"
    assert r.year_built == 1975
    assert r.approach_width == 85
    assert r.material == "3"
    assert r.length == 198
    assert r.deck_width == 98
    assert (r.deck, r.superstructure, r.substructure, r.culvert) == ("7", "6", "5", "N")
    assert r.inspection == "0623"
    assert r.frequency == 24
    assert r.nhs == "1"
    assert r.reconstructed == 0
    assert r.nbis_length == "Y"


def test_parse_accepts_bytes_and_line_endings() -> None:
    line = make_line(432).encode("latin-1") + b"\r\n"
    assert nbi.parse_record(line, 2005).year_built == 1975


def test_parse_wrong_length() -> None:
    with pytest.raises(ValueError, match="record length 432, expected 445"):
        nbi.parse_record(make_line(432), 2024)


def test_parse_lowercase_rating_and_blank_rebuilt() -> None:
    r = nbi.parse_record(make_line(culvert="n", reconstructed="    "), 2024)
    assert r.culvert == "N"
    assert r.reconstructed == 0


def test_parse_bad_numbers_are_none() -> None:
    r = nbi.parse_record(make_line(length="00x198", frequency="x4"), 2024)
    assert r.length is None
    assert r.frequency is None


def test_parse_non_ascii_digits_are_none() -> None:
    r = nbi.parse_record(make_line(year_built="١٢٣٤"), 2024)
    assert r.year_built is None


@given(
    year_built=st.integers(1000, 2999),
    length=st.integers(0, 999999),
    deck_width=st.integers(0, 9999),
    approach=st.integers(0, 9999),
    ratings=st.text(alphabet=nbi.RATING_CODES, min_size=4, max_size=4),
    month=st.integers(1, 12),
    yy=st.integers(0, 99),
)
def test_round_trip(
    year_built: int,
    length: int,
    deck_width: int,
    approach: int,
    ratings: str,
    month: int,
    yy: int,
) -> None:
    line = make_line(
        year_built=str(year_built),
        length=f"{length:06d}",
        deck_width=f"{deck_width:04d}",
        approach_width=f"{approach:04d}",
        deck=ratings[0],
        superstructure=ratings[1],
        substructure=ratings[2],
        culvert=ratings[3],
        inspection=f"{month:02d}{yy:02d}",
    )
    r = nbi.parse_record(line, 2024)
    assert r.year_built == year_built
    assert r.length == length
    assert r.deck_width == deck_width
    assert r.approach_width == approach
    assert r.deck + r.superstructure + r.substructure + r.culvert == ratings
    assert nbi.parse_mmyy(r.inspection) == (month, yy)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0623", (6, 23)), ("1200", (12, 0)), ("0123", (1, 23))],
)
def test_parse_mmyy_good(text: str, expected: tuple[int, int]) -> None:
    assert nbi.parse_mmyy(text) == expected


@pytest.mark.parametrize(
    "text", ["1323", "0023", "    ", "06 3", "062", "06233", "ab12"]
)
def test_parse_mmyy_bad(text: str) -> None:
    assert nbi.parse_mmyy(text) is None


def test_tenths_to_meters() -> None:
    assert nbi.tenths_to_meters(355) == 35.5
    assert nbi.tenths_to_meters(0) == 0.0


def run(year: int, lines: Iterable[bytes]) -> nbi.YearReport:
    return nbi.check_year(year, lines, stride=2)


def test_gate_passes_good_records() -> None:
    report = run(2024, good_lines(1000))
    assert report.ok
    assert report.reasons == ()
    assert report.records == 1000
    assert report.modal_length == 445
    assert report.off_length == 0
    assert dict(report.medians)["Item 49 length"] == 198


def test_gate_passes_with_some_off_length_records() -> None:
    def lines() -> Iterator[bytes]:
        yield from good_lines(1000, 432)
        for _ in range(150):
            yield b"x" * 427
        yield b"\r\n"

    report = run(2005, lines())
    assert report.ok
    assert report.off_length == 150


def test_gate_fails_wrong_length() -> None:
    report = run(2024, good_lines(1000, 432))
    assert not report.ok
    assert "record length 432 is not the expected 445" in report.reasons[0]


def test_gate_fails_too_many_off_length_records() -> None:
    def lines() -> Iterator[bytes]:
        yield from good_lines(500)
        for _ in range(400):
            yield b"x" * 427

    report = run(2024, lines())
    assert not report.ok
    assert "400 of 900 records" in report.reasons[0]


def test_gate_fails_empty_year() -> None:
    report = run(2024, iter([b"\r\n"]))
    assert report.reasons == ("no records",)


def test_gate_fails_too_few_highway_records() -> None:
    report = run(2024, good_lines(50))
    assert not report.ok
    assert "sampled highway records" in report.reasons[0]


def shifted(lines: Iterable[bytes]) -> Iterator[bytes]:
    for line in lines:
        body = line.rstrip(b"\r\n")
        yield body[:200] + b" " + body[200:-1] + b"\r\n"


def test_gate_fails_shifted_item() -> None:
    report = run(2024, shifted(good_lines(1000)))
    assert not report.ok
    names = " ".join(report.reasons)
    assert "Item 58 deck" in names
    assert "Item 90 inspection date" in names


def edited(lines: Iterable[bytes], **values: str) -> Iterator[bytes]:
    for i, _line in enumerate(lines):
        yield make_line(structure=str(i).rjust(15, "0"), **values).encode() + b"\n"


def test_gate_fails_rating_out_of_range() -> None:
    report = run(2024, edited(good_lines(1000), deck="X"))
    assert not report.ok
    assert any(r.startswith("Item 58 deck") for r in report.reasons)


def test_gate_fails_bad_mmyy() -> None:
    report = run(2024, edited(good_lines(1000), inspection="1399"))
    assert not report.ok
    assert any(r.startswith("Item 90") for r in report.reasons)


def test_gate_fails_year_built_range() -> None:
    report = run(2024, edited(good_lines(1000), year_built="1200"))
    assert any(r.startswith("Item 27") for r in report.reasons)


def test_gate_fails_year_reconstructed() -> None:
    report = run(2024, edited(good_lines(1000), reconstructed="12ab"))
    assert any(r.startswith("Item 106") for r in report.reasons)


def test_gate_fails_state_code() -> None:
    report = run(2024, edited(good_lines(1000), state="991"))
    assert any(r.startswith("Item 1 state") for r in report.reasons)


@pytest.mark.parametrize(
    ("values", "label"),
    [
        ({"state": GOOD["state"][:2] + "\u00b2"}, "Item 1 state"),
        ({"material": "\u00b3"}, "Item 43A material"),
    ],
)
def test_gate_fails_non_ascii_digits(values: dict[str, str], label: str) -> None:
    lines = (
        make_line(structure=str(i).rjust(15, "0"), **values).encode("latin-1") + b"\n"
        for i in range(1000)
    )
    report = run(2024, lines)
    assert any(r.startswith(label) for r in report.reasons)


@pytest.mark.parametrize(
    ("field", "good", "slip", "label"),
    [
        ("length", "000198", "001980", "Item 49 length"),
        ("length", "000198", "000020", "Item 49 length"),
        ("deck_width", "0098", "0980", "Item 52 deck width"),
        ("deck_width", "0098", "0010", "Item 52 deck width"),
        ("approach_width", "0085", "0850", "Item 32 approach width"),
        ("approach_width", "0085", "0009", "Item 32 approach width"),
    ],
)
def test_gate_fails_tenths_of_a_meter_slip(
    field: str, good: str, slip: str, label: str
) -> None:
    ok = run(2024, edited(good_lines(1000), **{field: good}))
    assert ok.ok
    bad = run(2024, edited(good_lines(1000), **{field: slip}))
    assert not bad.ok
    assert any(r.startswith(label) and "median" in r for r in bad.reasons)


def test_gate_median_ignores_zero_culvert_widths() -> None:
    report = run(2024, edited(good_lines(1000), deck_width="0000"))
    medians = dict(report.medians)
    assert medians["Item 52 deck width"] == 0.0
    assert not report.ok


def test_gate_ignores_non_highway_records_in_value_checks() -> None:
    def lines() -> Iterator[bytes]:
        yield from good_lines(1000)
        for _ in range(500):
            blank = make_line(record_type="2", deck=" ", length="      ")
            yield blank.encode() + b"\n"

    report = run(2024, lines())
    assert report.ok


def test_gate_result_keeps_and_drops_years() -> None:
    good = run(2024, good_lines(1000))
    bad = run(2023, good_lines(1000, 432))
    result = nbi.apply_gate([good, bad])
    assert result.kept == (2024,)
    assert result.dropped[0][0] == 2023
    text = result.summary()
    assert "dropped 1 year" in text
    assert "2023: record length 432" in text


def test_gate_result_all_passed() -> None:
    result = nbi.apply_gate([run(2024, good_lines(1000))])
    assert result.summary() == "layout gate: all 1 years passed"


def test_check_result_share_with_no_rows() -> None:
    assert nbi.CheckResult("x", 0, 0, 0.9).share == 0.0
    assert not nbi.CheckResult("x", 0, 0, 0.9).ok


def test_good_fixture_values_are_complete() -> None:
    assert set(GOOD) == set(POSITIONS)


@pytest.mark.parametrize("code", ["a", "3", "9", "0", " ", "*"])
def test_gate_refuses_bad_record_types(code: str) -> None:
    report = run(2024, edited(good_lines(1000), record_type=code))
    assert not report.ok
    assert any(r.startswith("Item 5A") for r in report.reasons)


@pytest.mark.parametrize("code", ["2", "A", "Z"])
def test_record_type_codes_are_valid_for_under_records(code: str) -> None:
    assert nbi.parse_record(make_line(record_type=code), 2024).record_type == code


def move_one_column(lines: Iterable[bytes], position: int) -> Iterator[bytes]:
    for line in lines:
        body = line.rstrip(b"\r\n")
        i = position - 1
        yield body[:i] + b" " + body[i:-1] + b"\n"


def test_gate_fails_a_shifted_record_type() -> None:
    report = run(2024, move_one_column(good_lines(1000), 19))
    assert not report.ok
    assert "shifted Item 5A" in report.reasons[0]


def test_gate_fails_a_shifted_nhs() -> None:
    report = run(2024, move_one_column(good_lines(1000), 360))
    assert any(r.startswith("Item 104") for r in report.reasons)


def test_nhs_and_nbis_limits_are_tight() -> None:
    limits = {c.name: c.min_share for c in nbi.CHECKS}
    assert limits["Item 104 NHS"] == 0.995
    assert limits["Item 112 NBIS length"] == 0.995


def test_gate_fails_year_built_after_the_file_year() -> None:
    ok = run(2024, edited(good_lines(1000), year_built="2025"))
    assert ok.ok
    bad = run(2024, edited(good_lines(1000), year_built="2029"))
    assert any(r.startswith("Item 27") for r in bad.reasons)


def test_gate_median_drops_zero_widths() -> None:
    def lines() -> Iterator[bytes]:
        for i in range(1000):
            width = "0000" if i % 3 else "0098"
            yield make_line(structure=str(i).rjust(15, "0"), deck_width=width).encode()

    report = run(2024, lines())
    assert dict(report.medians)["Item 52 deck width"] == 98.0
    assert report.ok


def test_drop_summary_has_a_next_step() -> None:
    bad = run(2023, good_lines(1000, 432))
    text = nbi.apply_gate([bad]).summary()
    assert text.endswith("then run fetch again.")


def test_wrong_length_message_has_a_next_step() -> None:
    with pytest.raises(ValueError, match="Check that the file is the 2024 NBI file"):
        nbi.parse_record(make_line(432), 2024)


def test_parse_prefix_needs_374() -> None:
    with pytest.raises(ValueError, match="at least"):
        nbi.parse_prefix("x" * 373)
    assert nbi.parse_prefix(make_line(374)).state == "011"
