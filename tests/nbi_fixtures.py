"""Synthetic NBI records with positions copied by hand from the FHWA format page."""

import zipfile
from collections.abc import Iterator
from pathlib import Path

POSITIONS = {
    "state": (1, 3),
    "structure": (4, 18),
    "record_type": (19, 19),
    "year_built": (157, 160),
    "approach_width": (176, 179),
    "material": (202, 202),
    "length": (223, 228),
    "deck_width": (239, 242),
    "deck": (259, 259),
    "superstructure": (260, 260),
    "substructure": (261, 261),
    "culvert": (263, 263),
    "inspection": (287, 290),
    "frequency": (291, 292),
    "nhs": (360, 360),
    "reconstructed": (362, 365),
    "nbis_length": (374, 374),
}

GOOD = {
    "state": "011",
    "structure": "000000000000123",
    "record_type": "1",
    "year_built": "1975",
    "approach_width": "0085",
    "material": "3",
    "length": "000198",
    "deck_width": "0098",
    "deck": "7",
    "superstructure": "6",
    "substructure": "5",
    "culvert": "N",
    "inspection": "0623",
    "frequency": "24",
    "nhs": "1",
    "reconstructed": "0000",
    "nbis_length": "Y",
}


def make_line(record_length: int = 445, /, **values: str) -> str:
    chars = [" "] * record_length
    merged = {**GOOD, **values}
    for name, (start, end) in POSITIONS.items():
        text = merged[name].ljust(end - start + 1)
        assert len(text) == end - start + 1, name
        chars[start - 1 : end] = list(text)
    return "".join(chars)


def good_lines(count: int, record_length: int = 445) -> Iterator[bytes]:
    widths = ["0060", "0085", "0120"]
    lengths = ["000090", "000198", "000350"]
    decks = ["0050", "0098", "0150"]
    for i in range(count):
        line = make_line(
            record_length,
            structure=str(i).rjust(15, "0"),
            approach_width=widths[i % 3],
            length=lengths[i % 3],
            deck_width=decks[i % 3],
            inspection=f"{i % 12 + 1:02d}23",
        )
        yield line.encode("latin-1") + b"\r\n"


def bridge_line(
    structure: str, inspection: str, rating: str = "6", **values: str
) -> str:
    base = {
        "structure": structure.rjust(15, "0"),
        "inspection": inspection,
        "deck": rating,
        "superstructure": rating,
        "substructure": rating,
    }
    return make_line(**{**base, **values})


def write_zip(path: Path, lines: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("aa.txt", "\r\n".join(lines) + "\r\n")
