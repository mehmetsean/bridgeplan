"""NBI Coding Guide reader: field table, record parser and layout gate."""

import statistics
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

RATING_CODES = "0123456789N"
RECORD_TYPES = "12ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FIPS_STATES = frozenset(
    "01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29"
    " 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56"
    " 66 72 78".split()
)
SAMPLE_STRIDE = 20
MIN_SAMPLE = 200
MIN_HIGHWAY_SHARE = 0.5
MAX_OFF_LENGTH_SHARE = 0.30


@dataclass(frozen=True)
class Field:
    name: str
    item: str
    start: int
    width: int
    units: str

    @property
    def end(self) -> int:
        return self.start + self.width - 1


FIELDS = (
    Field("state", "1", 1, 3, "FIPS state plus region digit"),
    Field("structure", "8", 4, 15, "text"),
    Field("record_type", "5A", 19, 1, "1, 2 or A to Z"),
    Field("year_built", "27", 157, 4, "year"),
    Field("approach_width", "32", 176, 4, "tenths of a meter, assumed decimal point"),
    Field("material", "43A", 202, 1, "code"),
    Field("length", "49", 223, 6, "tenths of a meter, assumed decimal point"),
    Field("deck_width", "52", 239, 4, "tenths of a meter, assumed decimal point"),
    Field("deck", "58", 259, 1, "rating 0 to 9 or N"),
    Field("superstructure", "59", 260, 1, "rating 0 to 9 or N"),
    Field("substructure", "60", 261, 1, "rating 0 to 9 or N"),
    Field("culvert", "62", 263, 1, "rating 0 to 9 or N"),
    Field("inspection", "90", 287, 4, "MMYY"),
    Field("frequency", "91", 291, 2, "months"),
    Field("nhs", "104", 360, 1, "0 or 1"),
    Field("reconstructed", "106", 362, 4, "year, 0000 if never"),
    Field("nbis_length", "112", 374, 1, "Y or N"),
)
FIELD_BY_NAME = {f.name: f for f in FIELDS}
LAST_POSITION = max(f.end for f in FIELDS)


def expected_length(year: int) -> int:
    if 2000 <= year <= 2011:
        return 432
    if 2012 <= year <= 2015:
        return 433
    if year == 2016:
        return 434
    if 2017 <= year <= 2025:
        return 445
    raise ValueError(f"no Coding Guide layout for year {year}")


@dataclass(frozen=True)
class Record:
    state: str
    structure: str
    record_type: str
    year_built: int | None
    approach_width: int | None
    material: str
    length: int | None
    deck_width: int | None
    deck: str
    superstructure: str
    substructure: str
    culvert: str
    inspection: str
    frequency: int | None
    nhs: str
    reconstructed: int | None
    nbis_length: str


def _text(line: str, name: str) -> str:
    f = FIELD_BY_NAME[name]
    return line[f.start - 1 : f.end].strip()


def _number(line: str, name: str, blank: int | None = None) -> int | None:
    text = _text(line, name)
    if text == "":
        return blank
    return int(text) if text.isdigit() and text.isascii() else None


def _rating(line: str, name: str) -> str:
    return _text(line, name).upper()


def parse_record(line: bytes | str, year: int) -> Record:
    if isinstance(line, bytes):
        line = line.decode("latin-1")
    line = line.rstrip("\r\n")
    want = expected_length(year)
    if len(line) != want:
        raise ValueError(
            f"record length {len(line)}, expected {want} for {year}."
            f" Check that the file is the {year} NBI file."
        )
    return parse_prefix(line)


def parse_prefix(line: bytes | str) -> Record:
    if isinstance(line, bytes):
        line = line.decode("latin-1")
    line = line.rstrip("\r\n")
    if len(line) < LAST_POSITION:
        raise ValueError(
            f"record length {len(line)}, need at least {LAST_POSITION} to read."
            " Check that each line is one whole NBI record."
        )
    return Record(
        state=_text(line, "state"),
        structure=_text(line, "structure"),
        record_type=_text(line, "record_type"),
        year_built=_number(line, "year_built"),
        approach_width=_number(line, "approach_width"),
        material=_text(line, "material"),
        length=_number(line, "length"),
        deck_width=_number(line, "deck_width"),
        deck=_rating(line, "deck"),
        superstructure=_rating(line, "superstructure"),
        substructure=_rating(line, "substructure"),
        culvert=_rating(line, "culvert"),
        inspection=_text(line, "inspection"),
        frequency=_number(line, "frequency"),
        nhs=_text(line, "nhs"),
        reconstructed=_number(line, "reconstructed", blank=0),
        nbis_length=_text(line, "nbis_length").upper(),
    )


def _ascii_digits(text: str) -> bool:
    return text.isascii() and text.isdigit()


def parse_mmyy(text: str) -> tuple[int, int] | None:
    if len(text) != 4 or not text.isdigit() or not text.isascii():
        return None
    month = int(text[:2])
    if not 1 <= month <= 12:
        return None
    return month, int(text[2:])


def tenths_to_meters(value: int) -> float:
    return value / 10


@dataclass(frozen=True)
class Check:
    name: str
    test: Callable[[Record, int], bool]
    min_share: float


def _state_ok(r: Record, year: int) -> bool:
    state = r.state
    return len(state) == 3 and state[:2] in FIPS_STATES and _ascii_digits(state[2])


def _year_ok(r: Record, year: int) -> bool:
    return r.year_built is not None and 1700 <= r.year_built <= year + 1


def _rebuilt_ok(r: Record, year: int) -> bool:
    if r.reconstructed is None:
        return False
    return r.reconstructed == 0 or 1700 <= r.reconstructed <= year + 1


def _record_type_ok(r: Record, year: int) -> bool:
    return len(r.record_type) == 1 and r.record_type in RECORD_TYPES


CHECKS = (
    Check("Item 1 state code", _state_ok, 0.999),
    Check("Item 8 structure number", lambda r, y: r.structure != "", 0.999),
    Check("Item 5A record type", _record_type_ok, 0.999),
    Check("Item 27 year built", _year_ok, 0.98),
    Check("Item 32 approach width", lambda r, y: r.approach_width is not None, 0.98),
    Check("Item 43A material", lambda r, y: _ascii_digits(r.material), 0.98),
    Check("Item 49 length", lambda r, y: r.length is not None, 0.98),
    Check("Item 52 deck width", lambda r, y: r.deck_width is not None, 0.98),
    Check("Item 58 deck", lambda r, y: r.deck in tuple(RATING_CODES), 0.98),
    Check(
        "Item 59 superstructure",
        lambda r, y: r.superstructure in tuple(RATING_CODES),
        0.98,
    ),
    Check(
        "Item 60 substructure", lambda r, y: r.substructure in tuple(RATING_CODES), 0.98
    ),
    Check("Item 62 culvert", lambda r, y: r.culvert in tuple(RATING_CODES), 0.98),
    Check(
        "Item 90 inspection date",
        lambda r, y: parse_mmyy(r.inspection) is not None,
        0.98,
    ),
    Check("Item 91 frequency", lambda r, y: r.frequency is not None, 0.98),
    Check("Item 104 NHS", lambda r, y: r.nhs in ("0", "1"), 0.995),
    Check("Item 106 year reconstructed", _rebuilt_ok, 0.98),
    Check("Item 112 NBIS length", lambda r, y: r.nbis_length in ("Y", "N"), 0.995),
)

MEDIAN_BANDS = (
    ("Item 32 approach width", "approach_width", 40, 250),
    ("Item 49 length", "length", 100, 600),
    ("Item 52 deck width", "deck_width", 50, 250),
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    valid: int
    total: int
    min_share: float

    @property
    def share(self) -> float:
        return self.valid / self.total if self.total else 0.0

    @property
    def ok(self) -> bool:
        return self.share >= self.min_share


@dataclass(frozen=True)
class YearReport:
    year: int
    records: int
    modal_length: int
    expected_length: int
    off_length: int
    sampled: int
    checks: tuple[CheckResult, ...]
    medians: tuple[tuple[str, float], ...]
    reasons: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.reasons


def _clean(line: bytes) -> bytes:
    return line.rstrip(b"\r\n")


def check_year(
    year: int, lines: Iterable[bytes], stride: int = SAMPLE_STRIDE
) -> YearReport:
    want = expected_length(year)
    lengths: Counter[int] = Counter()
    sample: list[Record] = []
    for line in lines:
        line = _clean(line)
        if not line:
            continue
        lengths[len(line)] += 1
        if len(line) == want and lengths[want] % stride == 1:
            sample.append(parse_record(line, year))
    return _judge(year, want, lengths, sample)


def _judge(
    year: int, want: int, lengths: Counter[int], sample: list[Record]
) -> YearReport:
    total = sum(lengths.values())
    reasons: list[str] = []
    modal = lengths.most_common(1)[0][0] if total else 0
    off = total - lengths[want]
    if total == 0:
        reasons.append("no records")
    elif modal != want:
        reasons.append(f"record length {modal} is not the expected {want}")
    elif off / total > MAX_OFF_LENGTH_SHARE:
        reasons.append(
            f"{off} of {total} records are not {want} characters long"
            f" (limit {MAX_OFF_LENGTH_SHARE:.0%})"
        )
    highway = [r for r in sample if r.record_type == "1"]
    checks: list[CheckResult] = []
    medians: list[tuple[str, float]] = []
    if modal == want and sample and len(highway) / len(sample) < MIN_HIGHWAY_SHARE:
        reasons.append(
            f"Item 5A = 1 in only {len(highway)} of {len(sample)} sampled records,"
            f" need {MIN_HIGHWAY_SHARE:.0%} (shifted Item 5A?)"
        )
    elif modal == want and total and len(highway) < MIN_SAMPLE:
        reasons.append(
            f"only {len(highway)} sampled highway records, need {MIN_SAMPLE}"
        )
    elif modal == want and total:
        checks = _run_checks(year, sample, highway)
        medians = _run_medians(highway)
        for c in checks:
            if not c.ok:
                reasons.append(
                    f"{c.name}: {c.share:.1%} valid in {c.total} sampled records,"
                    f" need {c.min_share:.1%}"
                )
        for name, value, low, high in _median_rows(medians):
            if not low <= value <= high:
                reasons.append(
                    f"{name}: median {value:g} is outside {low} to {high}"
                    " (check the file for a tenths of a meter slip)"
                )
    return YearReport(
        year,
        total,
        modal,
        want,
        off,
        len(sample),
        tuple(checks),
        tuple(medians),
        tuple(reasons),
    )


def _run_checks(
    year: int, sample: list[Record], highway: list[Record]
) -> list[CheckResult]:
    out = []
    for check in CHECKS:
        rows = sample if check.name == "Item 5A record type" else highway
        valid = sum(1 for r in rows if check.test(r, year))
        out.append(CheckResult(check.name, valid, len(rows), check.min_share))
    return out


def _run_medians(highway: list[Record]) -> list[tuple[str, float]]:
    out = []
    for name, attr, _low, _high in MEDIAN_BANDS:
        values = [getattr(r, attr) for r in highway]
        positive = [v for v in values if v is not None and v > 0]
        out.append((name, float(statistics.median(positive)) if positive else 0.0))
    return out


def _median_rows(
    medians: list[tuple[str, float]],
) -> list[tuple[str, float, int, int]]:
    bands = {name: (low, high) for name, _a, low, high in MEDIAN_BANDS}
    return [(n, v, *bands[n]) for n, v in medians]


@dataclass(frozen=True)
class GateResult:
    kept: tuple[int, ...]
    dropped: tuple[tuple[int, tuple[str, ...]], ...]

    def summary(self) -> str:
        if not self.dropped:
            return f"layout gate: all {len(self.kept)} years passed"
        lines = [f"layout gate: dropped {len(self.dropped)} year(s)"]
        for year, reasons in self.dropped:
            lines.append(f"  {year}: " + "; ".join(reasons))
        lines.append(
            "Check those files against docs/nbi_fields.md, then run fetch again."
        )
        return "\n".join(lines)


def apply_gate(reports: Iterable[YearReport]) -> GateResult:
    kept = []
    dropped = []
    for r in reports:
        if r.ok:
            kept.append(r.year)
        else:
            dropped.append((r.year, r.reasons))
    return GateResult(tuple(kept), tuple(dropped))
