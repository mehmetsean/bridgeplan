"""Print the per-year NBI size and record tables used in docs/nbi_fields.md.

Usage: python scripts/nbi_profile.py [folder]   (default data/raw)
The folder holds the pinned zips, named 2000.zip to 2025.zip.
"""

import sys
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bridgeplan import nbi

ITEM_5A = nbi.FIELD_BY_NAME["record_type"].start - 1
ITEM_58 = nbi.FIELD_BY_NAME["deck"].start - 1
ITEM_27 = nbi.FIELD_BY_NAME["year_built"]
ITEM_104 = nbi.FIELD_BY_NAME["nhs"]


@dataclass
class YearProfile:
    year: int
    zip_bytes: int = 0
    unzipped_bytes: int = 0
    record_length: int = 0
    same_length: int = 0
    other_length: int = 0
    other_with_5a_1: int = 0
    not_5a_1: int = 0
    not_5a_1_blank_58: int = 0
    other_tails: Counter[int] = field(default_factory=Counter)
    other_checked: int = 0
    other_item_27_ok: int = 0
    other_item_104_ok: int = 0


def _byte(line: bytes, index: int) -> bytes:
    return line[index : index + 1]


def add_record(p: YearProfile, line: bytes) -> None:
    is_highway = _byte(line, ITEM_5A) == b"1"
    if not is_highway:
        p.not_5a_1 += 1
        if _byte(line, ITEM_58) == b" ":
            p.not_5a_1_blank_58 += 1
    if len(line) == p.record_length:
        p.same_length += 1
        return
    p.other_length += 1
    p.other_tails[len(line)] += 1
    if is_highway:
        p.other_with_5a_1 += 1
    if len(line) >= ITEM_104.end:
        p.other_checked += 1
        text = line[ITEM_27.start - 1 : ITEM_27.end]
        if text.isdigit() and 1700 <= int(text) <= p.year + 1:
            p.other_item_27_ok += 1
        if line[ITEM_104.start - 1 : ITEM_104.end] in (b"0", b"1"):
            p.other_item_104_ok += 1


def profile_year(year: int, path: Path) -> YearProfile:
    p = YearProfile(year, zip_bytes=path.stat().st_size)
    p.record_length = nbi.expected_length(year)
    with zipfile.ZipFile(path) as zf:
        p.unzipped_bytes = sum(i.file_size for i in zf.infolist())
        for info in zf.infolist():
            if not info.filename.lower().endswith(".txt"):
                continue
            with zf.open(info) as member:
                for raw in member:
                    line = raw.rstrip(b"\r\n")
                    if line:
                        add_record(p, line)
    return p


def table_row(p: YearProfile) -> str:
    return (
        f"| {p.year} | {p.zip_bytes / 1e6:.1f} | {p.unzipped_bytes / 1e6:.1f}"
        f" | {p.record_length} | {p.same_length:,} | {p.other_length:,}"
        f" | {p.other_with_5a_1:,} | {p.not_5a_1:,} |"
    )


def detail_row(p: YearProfile) -> str:
    tails = ", ".join(f"{n}: {c:,}" for n, c in sorted(p.other_tails.items()))
    if p.other_checked:
        share_27 = f"{p.other_item_27_ok / p.other_checked:.1%}"
        share_104 = f"{p.other_item_104_ok / p.other_checked:.1%}"
    else:
        share_27 = share_104 = "none"
    return (
        f"| {p.year} | {tails or 'none'} | {p.not_5a_1:,} | {p.not_5a_1_blank_58:,}"
        f" | {share_27} | {share_104} |"
    )


TABLE_HEAD = (
    "| Year | Zip MB | Unzipped MB | Record length | Records of that length"
    " | Records of another length | Another length with Item 5A = 1"
    " | Item 5A other than 1 (any length) |\n|---|---|---|---|---|---|---|---|"
)
DETAIL_HEAD = (
    "| Year | Lengths of the other-length records (length: records)"
    " | Item 5A other than 1 | of those, Item 58 blank"
    " | Other-length records with a valid Item 27"
    " | Other-length records with a valid Item 104 |\n|---|---|---|---|---|---|"
)


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    folder = Path(argv[1]) if len(argv) > 1 else Path("data/raw")
    for y in range(2000, 2026):
        zip_path = folder / f"{y}.zip"
        if not zip_path.is_file():
            print(
                f"Missing {zip_path}. Run bridgeplan fetch first,"
                " or pass the folder that holds the zips.",
                file=sys.stderr,
            )
            return 1
    profiles = [profile_year(y, folder / f"{y}.zip") for y in range(2000, 2026)]
    print(TABLE_HEAD)
    for p in profiles:
        print(table_row(p))
    print(f"\nTotals: {sum(p.zip_bytes for p in profiles):,} bytes zipped,")
    print(f"{sum(p.unzipped_bytes for p in profiles):,} bytes unzipped\n")
    print(DETAIL_HEAD)
    for p in profiles:
        if p.other_length or p.not_5a_1:
            print(detail_row(p))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
